// LD_PRELOAD interposer that counts HIP traffic and self-time per call family, and
// tags every copy with the stream family it was issued on, so a server's fixed cost
// per request is attributed to real calls instead of inferred.
//
// Preload it ahead of the runtime under test:
//   LD_PRELOAD="alloc-shim.so <libamdhip64>" <probe or server>
// RTLD_NEXT from the shim resolves to the runtime behind it, so one shim serves the
// stock run and the HRX run. Signals: SIGUSR1 dumps, SIGUSR2 zeroes the counters, so
// a dump taken after the requests reports only their traffic. The summary also prints
// at exit.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <hip/hip_runtime.h>

#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NBUCKET 8
static const size_t bucket_edge[NBUCKET] = {
    1024, 16 * 1024, 256 * 1024, 1024 * 1024, 8 * 1024 * 1024, 64 * 1024 * 1024,
    512 * 1024 * 1024, (size_t)1 << 40};

typedef struct {
  long calls;
  double us_total;
  double us_max;
  size_t bytes;
  long by_bucket[NBUCKET];
} stat_t;

// Stream families: which creation call produced a stream handle.
enum {
  K_DEFAULT,   // the NULL legacy stream
  K_CREATED,   // hipStreamCreate / hipStreamCreateWithFlags
  K_PRIORITY,  // hipStreamCreateWithPriority
  K_TRANSFER,  // hipHRXStreamCreateTransfer
  K_OTHER,     // seen but never registered
  K_COUNT
};
static const char *kname[K_COUNT] = {"default", "created", "priority", "transfer", "other"};

#define MAXREG 8192
typedef struct { void *handle; int kind; } reg_t;
static reg_t reg[MAXREG];
static int nreg;

static stat_t s_malloc, s_free, s_managed, s_hostmalloc, s_hostfree, s_masync,
    s_fasync, s_hostreg, s_hostunreg, s_launch, s_modlaunch, s_graphlaunch,
    s_memset, s_memcpy_sync, s_memcpy2d, s_streamsync, s_streamquery, s_devsync,
    s_evsync, s_eventrecord, s_streamwait, s_streamcreate, s_streamdestroy,
    s_transfercreate, s_transferfail, s_eventquery, s_eventcreate, s_eventcreatefail,
    s_eventdestroy;
static stat_t s_copy[K_COUNT];

// Kernel launches, named. HIP hands hipLaunchKernel a kernel handle, an 8-byte object in
// .data.rel.ro, not a text stub. dladdr only reports .dynsym symbols, so record its
// nearest symbol AND the distance to it: nm_vaddr(name) + delta is the handle's real
// address, and that needs no guess about where the library was mapped. Handles sit 8
// bytes apart, so a guessed shift names the wrong kernel by whole slots.
#define MAXSYM 512
typedef struct {
  const void *func;
  char name[96];       // dladdr's nearest .dynsym symbol, "__device_stub__" prefix cut
  char module[48];
  unsigned long delta; // func - dli_saddr, 0 when dladdr named it exactly
  unsigned long off;   // func - dli_fbase, kept for reference only
  stat_t st;
  long dev_n;          // sampled launches whose events were harvested
  double dev_us;       // their device time
  double dev_us_max;
} sym_t;
static sym_t sym[MAXSYM];
static int nsym;

// And where the launch came from. HIP 7 hands hipLaunchKernel a handle inside the loaded
// code object, which no symbol table names, but the caller is ordinary .text, so the
// return address names the ggml site that issued it. That is the better question anyway:
// it points at a code path, not a kernel.
#define MAXSITE 512
typedef struct {
  void *ret;
  char module[48];
  char name[96];       // dladdr's nearest .dynsym symbol, for a quick read of the dump
  unsigned long off;   // ret - dli_fbase, the vaddr: resolve against .text offline
  stat_t st;
  long gap_calls;      // GAP=1: host us from the previous launch ON THIS THREAD to this one
  double gap_us;
  double gap_us_max;
} site_t;
static site_t site[MAXSITE];
static int nsite;
static long gap_gen;   // bumped on reset; threads skip their first delta after a generation change
static int gap_on;     // GAP=1: time the host interval between successive launches per thread

// On-device kernel time, sampled. The census says how many calls and how many threads, and
// the arms agree on those and on copy bytes, yet the port needs 2.9 s more with the GPU 99%
// busy for the whole request. So the question left is the rate: same kernel, same grid, more
// device ms. KTIME=1 brackets every KTIME_EVERYth launch with events on that launch's own
// stream; sampling keeps the added stream work small and lets the totals be multiplied back.
static int ktime_on;
static long kstride = 8;
static long kseq;
static int evdbg;   // EVDEBUG=1: dprintf every shim event call that fails, live to stderr
#define KEV 32768  // 4096 still overflowed on the bh census (no-slot=4202): the host keeps
                   // enqueuing through a drain, so open brackets pile up ~8k deep
typedef struct {
  hipEvent_t a, b;
  int sym;    // index into sym[]
  void * ret; // launch site of this bracketed call: gap attribution
  hipStream_t stream;
  int b_rec;  // b event recorded by kev_drop: harvest must never query an unrecorded event
  int prev;   // previous bracketed slot on this stream, or -1
  long prev_gen;
  long gen;
  double t_rec;  // wall us at ev_record(a); 0 = do not emit a queued row (boot, reset)
  const char * cname;  // non-NULL = copy bracket; kernel rows use sym instead
  size_t cbytes;
  int used;
} kev_t;

// Device-side idle between consecutive bracketed launches on the SAME stream (needs
// KTIME_EVERY=1 so no unsampled kernel hides in the gap). The 9.82 arithmetic says the deficit
// is wall minus kernel time; this splits that time by the site of the launch that follows it.
#define KLAST 256
typedef struct { hipStream_t st; int slot; double host_us; } klast_t;
static klast_t klast[KLAST];
static int nklast;
#define GSITE_MAX 256
typedef struct {
  void * ret;
  char module[48];
  char name[96];
  unsigned long off;
  long n;
  double us;
  double us_max;
} gsite_t;
static gsite_t gsite[GSITE_MAX];
static int ng_site;
static double gap_dev_us;   // total device idle between sampled launches

// Copy-site attribution (CSITE=1): which code issues memcpyAsync on non-transfer streams.
// Under the port those copies serialize with kernels (journal 9.92), so the site that still
// uses a GC stream is the fix target.
static int csite_on;
typedef struct {
  void * ret;
  char module[48];
  char name[96];
  unsigned long off;
  long n;
  long long bytes;
  long fam[K_COUNT];
} csite_t;
static csite_t csite[GSITE_MAX];
static int nc_site;
static kev_t kev[KEV];
static int kev_free[KEV]; static int nfree_kev;  // slot stack: a full-ring scan per take costs
                                                 // more than the launch it brackets (32k deep)
static int kev_fifo[KEV]; static int fifo_head, fifo_n;  // open brackets oldest first: the
                                                 // oldest completes first, so harvest scans here
static long kev_taken;   // launches bracketed
static long kev_done;    // pairs harvested
static long kev_lost;    // ring was full, launch not bracketed

// Recursive: kev_harvest and the SLOW ring interleave lock-held sections with lock-taking
// helpers (sym_lookup, slowlog); a static DEFAULT mutex self-deadlocks on a re-entry path.
static pthread_mutex_t lock;
static __thread int inside;

static double now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

static double t_load;  // so each dump says when it was taken, not just why

static void add(stat_t *s, size_t bytes, double us) {
  s->calls++;
  s->us_total += us;
  if (us > s->us_max) s->us_max = us;
  s->bytes += bytes;
  for (int i = 0; i < NBUCKET; i++) {
    if (bytes <= bucket_edge[i]) {
      s->by_bucket[i]++;
      break;
    }
  }
}

static void note2(stat_t *a, stat_t *b, size_t bytes, double us) {
  if (inside) return;
  inside = 1;
  pthread_mutex_lock(&lock);
  add(a, bytes, us);
  if (b) add(b, bytes, us);
  pthread_mutex_unlock(&lock);
  inside = 0;
}

static void note(stat_t *s, size_t bytes, double us) { note2(s, NULL, bytes, us); }

// SLOWLOG=<ms>: record every interposed call whose wall exceeds this many ms, in append
// order, so one long stall reads as a call sequence. The 16k census is dominated by a single
// ~2.85 s stall at one quiesce point (journal 9.97); the per-call tables aggregate it away.
static double slow_ms;
static int slow_on;
#define SLOWMAX 32768
static char slow[SLOWMAX][384];
static int nslow;

// Caller holds the lock.
static void slowlog_l(const char *name, double us, const char *aux) {
  if (nslow < SLOWMAX) {
    struct timespec ts;
    struct tm tmv;
    clock_gettime(CLOCK_REALTIME, &ts);
    localtime_r(&ts.tv_sec, &tmv);
    snprintf(slow[nslow], sizeof slow[0], "%02d:%02d:%02d.%03d %-20s %9.1f ms  %s",
             tmv.tm_hour, tmv.tm_min, tmv.tm_sec, (int) (ts.tv_nsec / 1000000),
             name, us / 1e3, aux);
    nslow++;
  }
}

static void slowlog(const char *name, double us, const char *aux) {
  pthread_mutex_lock(&lock);
  slowlog_l(name, us, aux);
  pthread_mutex_unlock(&lock);
}

static void slowlogf(const char *name, double us, const char *fmt, ...) {
  char aux[140];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(aux, sizeof aux, fmt, ap);
  va_end(ap);
  slowlog(name, us, aux);
}
#define SLOW(name, us, ...) \
  do { if (slow_on && (us) >= slow_ms * 1e3) slowlogf(name, us, __VA_ARGS__); } while (0)

// Caller holds the lock.
static sym_t *sym_lookup(const void *func) {
  for (int i = 0; i < nsym; i++) {
    if (sym[i].func == func) {
      return &sym[i];
    }
  }
  if (nsym >= MAXSYM) {
    return NULL;
  }
  sym_t *s = &sym[nsym++];
  memset(s, 0, sizeof *s);
  s->func = func;
  Dl_info info;
  const char *name = NULL;
  if (dladdr(func, &info)) {
    name = info.dli_sname;
    s->off = info.dli_fbase ? (unsigned long) ((char *) func - (char *) info.dli_fbase) : 0;
    s->delta = info.dli_saddr ? (unsigned long) ((char *) func - (char *) info.dli_saddr) : 0;
    const char *base = info.dli_fname ? info.dli_fname : "?";
    const char *slash = strrchr(base, '/');
    snprintf(s->module, sizeof s->module, "%s", slash ? slash + 1 : base);
  } else {
    s->off = 0;
    s->delta = 0;
    snprintf(s->module, sizeof s->module, "?");
  }
  // hipcc names the host side __device_stub__<kernel>; the prefix carries no information
  if (name && strncmp(name, "__device_stub__", 15) == 0) {
    name += 15;
  }
  snprintf(s->name, sizeof s->name, "%s", name ? name : "?");
  return s;
}

static stat_t s_launch_k[K_COUNT];   // dispatch split by the stream family it rode

// Caller holds the lock.
static site_t *site_lookup(void *ret) {
  for (int i = 0; i < nsite; i++) {
    if (site[i].ret == ret) {
      return &site[i];
    }
  }
  if (nsite >= MAXSITE) {
    return NULL;
  }
  site_t *s = &site[nsite++];
  memset(s, 0, sizeof *s);
  s->ret = ret;
  Dl_info info;
  if (dladdr(ret, &info)) {
    s->off = info.dli_fbase ? (unsigned long) ((char *) ret - (char *) info.dli_fbase) : 0;
    const char *base = info.dli_fname ? info.dli_fname : "?";
    const char *slash = strrchr(base, '/');
    snprintf(s->module, sizeof s->module, "%s", slash ? slash + 1 : base);
    snprintf(s->name, sizeof s->name, "%s", info.dli_sname ? info.dli_sname : "?");
  } else {
    snprintf(s->module, sizeof s->module, "?");
    snprintf(s->name, sizeof s->name, "?");
  }
  return s;
}

static void note_launch(const void *func, void *ret, int kind, unsigned long long threads,
                        double us, double t0) {
  if (inside) return;
  inside = 1;
  // host gap since this thread's previous launch, bucketed by the LATER call's site:
  // if the deficit is the host delaying dispatch, the sums name the ggml site that owns it
  static _Thread_local double tl_t0;
  static _Thread_local long tl_gen;
  double gap = 0.0;
  if (gap_on && tl_t0 > 0.0 && tl_gen == gap_gen) gap = t0 - tl_t0;
  tl_t0 = t0;
  pthread_mutex_lock(&lock);
  tl_gen = gap_gen;
  add(&s_launch, 0, us);
  add(&s_launch_k[kind], 0, us);
  sym_t *s = sym_lookup(func);
  if (s) add(&s->st, (size_t) threads, us);
  site_t *w = site_lookup(ret);
  if (w) {
    add(&w->st, (size_t) threads, us);
    if (gap > 0.0) {
      w->gap_calls++;
      w->gap_us += gap;
      if (gap > w->gap_us_max) w->gap_us_max = gap;
    }
  }
  pthread_mutex_unlock(&lock);
  inside = 0;
}

static int kind_register(void *handle, int kind) {
  pthread_mutex_lock(&lock);
  for (int i = 0; i < nreg; i++) {
    if (reg[i].handle == handle) {
      reg[i].kind = kind;
      pthread_mutex_unlock(&lock);
      return kind;
    }
  }
  if (nreg < MAXREG) {
    reg[nreg].handle = handle;
    reg[nreg].kind = kind;
    nreg++;
  }
  pthread_mutex_unlock(&lock);
  return kind;
}

static int kind_of(void *handle) {
  if (!handle) return K_DEFAULT;
  int kind = K_OTHER;
  pthread_mutex_lock(&lock);
  for (int i = 0; i < nreg; i++) {
    if (reg[i].handle == handle) {
      kind = reg[i].kind;
      break;
    }
  }
  pthread_mutex_unlock(&lock);
  return kind;
}

static void kind_forget(void *handle) {
  pthread_mutex_lock(&lock);
  for (int i = 0; i < nreg; i++) {
    if (reg[i].handle == handle) {
      reg[i] = reg[nreg - 1];
      nreg--;
      break;
    }
  }
  pthread_mutex_unlock(&lock);
}

#define REAL(name, proto)                                                    \
  static hipError_t(*real) proto = NULL;                                     \
  if (!real) real = (hipError_t(*) proto) dlsym(RTLD_NEXT, #name);           \
  if (!real) return hipErrorNotSupported;

// The event calls go through RTLD_NEXT: the shim exports hipEventRecord itself, so a
// plain call here would land back on its own hook.
static hipError_t (*ev_query)(hipEvent_t) = NULL;
static hipError_t (*ev_elapsed)(float *, hipEvent_t, hipEvent_t) = NULL;
static hipError_t (*ev_create)(hipEvent_t *) = NULL;
static hipError_t (*ev_record)(hipEvent_t, hipStream_t) = NULL;
static hipError_t (*ev_getlast)(void) = NULL;

static void ev_syms(void) {
  if (ev_query) return;
  ev_query = (hipError_t(*)(hipEvent_t)) dlsym(RTLD_NEXT, "hipEventQuery");
  ev_elapsed = (hipError_t(*)(float *, hipEvent_t, hipEvent_t))
                   dlsym(RTLD_NEXT, "hipEventElapsedTime");
  ev_create = (hipError_t(*)(hipEvent_t *)) dlsym(RTLD_NEXT, "hipEventCreate");
  ev_record = (hipError_t(*)(hipEvent_t, hipStream_t))
                  dlsym(RTLD_NEXT, "hipEventRecord");
  ev_getlast = (hipError_t(*)(void)) dlsym(RTLD_NEXT, "hipGetLastError");
}

// Harvest finished pairs, a bounded window per call: a full ring scan for every sampled
// launch would be 512 driver calls each time, more overhead than the number is worth.
// Slots finish out of order across streams, so this skips rather than stops.
static void csite_note(void * ret, int kind, size_t bytes) {   // takes the lock itself
  pthread_mutex_lock(&lock);
  csite_t * c = NULL;
  for (int i = 0; i < nc_site; i++)
    if (csite[i].ret == ret) { c = &csite[i]; break; }
  if (!c && nc_site < GSITE_MAX) {
    c = &csite[nc_site++];
    memset(c, 0, sizeof *c);
    c->ret = ret;
    Dl_info info;
    if (dladdr(ret, &info)) {
      c->off = info.dli_fbase ? (unsigned long) ((char *) ret - (char *) info.dli_fbase) : 0;
      const char * base = info.dli_fname ? info.dli_fname : "?";
      const char * slash = strrchr(base, '/');
      snprintf(c->module, sizeof c->module, "%s", slash ? slash + 1 : base);
      snprintf(c->name, sizeof c->name, "%s", info.dli_sname ? info.dli_sname : "?");
    } else {
      snprintf(c->module, sizeof c->module, "?");
      snprintf(c->name, sizeof c->name, "?");
    }
  }
  if (c) {
    c->n++;
    c->bytes += (long long) bytes;
    c->fam[kind]++;
  }
  pthread_mutex_unlock(&lock);
}

static gsite_t * gsite_lookup(void * ret) {   // caller holds the lock
  for (int i = 0; i < ng_site; i++)
    if (gsite[i].ret == ret) return &gsite[i];
  if (ng_site >= GSITE_MAX) return NULL;
  gsite_t * g = &gsite[ng_site++];
  memset(g, 0, sizeof *g);
  g->ret = ret;
  Dl_info info;
  if (dladdr(ret, &info)) {
    g->off = info.dli_fbase ? (unsigned long) ((char *) ret - (char *) info.dli_fbase) : 0;
    const char * base = info.dli_fname ? info.dli_fname : "?";
    const char * slash = strrchr(base, '/');
    snprintf(g->module, sizeof g->module, "%s", slash ? slash + 1 : base);
    snprintf(g->name, sizeof g->name, "%s", info.dli_sname ? info.dli_sname : "?");
  } else {
    snprintf(g->module, sizeof g->module, "?");
    snprintf(g->name, sizeof g->name, "?");
  }
  return g;
}

static int klast_slot(hipStream_t st, int set_to, int * have_prev, double * prev_host_us) {
  // caller holds the lock; returns prev slot or -1, plus whether a prev existed and when it was taken
  for (int i = 0; i < nklast; i++) {
    if (klast[i].st == st) {
      int prev = klast[i].slot;
      *have_prev = 1;
      *prev_host_us = klast[i].host_us;
      if (set_to >= 0) { klast[i].slot = set_to; klast[i].host_us = now_us(); }
      return prev;
    }
  }
  if (nklast < KLAST) { klast[nklast].st = st; klast[nklast].slot = set_to; klast[nklast].host_us = now_us(); nklast++; }
  *have_prev = 0;
  return -1;
}

// Shared row formatting: the caller of a bracketed call, and the wall clock of the moment
// the bracket was recorded (harvest time minus residency), so drain rows sort by enqueue.
static void fmt_site(void * ret, char * out, size_t n) {
  Dl_info di;
  if (ret && dladdr(ret, &di) && di.dli_sname)
    snprintf(out, n, "%s+0x%lx", di.dli_sname,
             (unsigned long) ((char *) ret - (char *) di.dli_saddr));
  else if (ret && dladdr(ret, &di) && di.dli_fbase)
    snprintf(out, n, "? @0x%lx", (unsigned long) ((char *) ret - (char *) di.dli_fbase));
  else
    snprintf(out, n, "?");
}

static void fmt_enq(double q_us, char * out, size_t n) {
  struct timespec ts;
  struct tm tmv;
  clock_gettime(CLOCK_REALTIME, &ts);
  long long ns = (long long) ts.tv_nsec - (long long) (q_us * 1000.0);
  time_t s = ts.tv_sec;
  while (ns < 0) { ns += 1000000000LL; s--; }
  localtime_r(&s, &tmv);
  snprintf(out, n, " enq=%02d:%02d:%02d.%03d", tmv.tm_hour, tmv.tm_min, tmv.tm_sec,
           (int) (ns / 1000000));
}

static void kev_harvest(int win) {   // caller holds the lock
  if (!ev_query) return;
  int ours = 0;
  int lim = fifo_n < win ? fifo_n : win;
  for (int t = 0; t < lim; t++) {
    int p = (fifo_head + t) % KEV;
    int idx = kev_fifo[p];
    if (idx < 0) continue;
    kev_t *k = &kev[idx];
    if (!k->b_rec) continue;   // b not recorded yet (take -> real -> drop window): unrecorded
                               // events make query/elapsed fail and set a residue the app trips on
    hipError_t q = ev_query(k->b);
    if (q == hipErrorNotReady) continue;   // not done: keep the bracket on the fifo. elapsed on a
                                           // pair still running returns 600 and loses the row
    if (q != hipSuccess) {                 // our failing query sets residue the app would trip on
      ours = 1;
      if (evdbg) dprintf(2, "alloc-shim: harvest ev_query -> %d strm=%s cname=%s\n",
                         q, kname[kind_of(k->stream)], k->cname ? k->cname : "k");
      continue;
    }
    float ms = 0.f;
    hipError_t e = hipSuccess;
    if (ev_elapsed) e = ev_elapsed(&ms, k->a, k->b);
    if (e == hipSuccess) {
      if (k->cname) {   // copy/graph bracket: residency names the head-of-line object wall time cannot see
        if (slow_on && k->t_rec > 0) {
          double q = now_us() - k->t_rec;
          if (q >= slow_ms * 1e3) {
            char aux[320], site[64], enq[24];
            fmt_site(k->ret, site, sizeof site);
            fmt_enq(q, enq, sizeof enq);
            snprintf(aux, sizeof aux, "op=%s n=%zu strm=%s#%x site=%s dev=%.1f ms%s",
                     k->cname, k->cbytes, kname[kind_of(k->stream)],
                     (unsigned) ((uintptr_t) k->stream) & 0xffffff, site, ms, enq);
            slowlog_l("op-queued", q, aux);
          }
        }
      } else if (k->sym >= 0 && k->sym < nsym) {
        sym_t *s = &sym[k->sym];
        s->dev_n++;
        s->dev_us += ms * 1000.0;
        if (ms * 1000.0 > s->dev_us_max) s->dev_us_max = ms * 1000.0;
        kev_done++;
        // gap: previous bracketed launch's b event to this launch's a event, same stream.
        // The events outlive the slot's used flag (prev is almost always harvested before the
        // consumer's turn); the gen check alone proves the partner bracket was not recycled.
        if (k->prev >= 0 && kev[k->prev].gen == k->prev_gen) {
          float gm = 0.f;
          if (ev_elapsed(&gm, kev[k->prev].b, k->a) == hipSuccess && gm >= 0.f) {
            gsite_t * g = gsite_lookup(k->ret);
            if (g) {
              g->n++;
              g->us += gm * 1000.0;
              if (gm * 1000.0 > g->us_max) g->us_max = gm * 1000.0;
            }
            gap_dev_us += gm * 1000.0;
          }
        }
        // queue residency of this bracket (record -> observed ready): during a stall the
        // chain queued ahead resolves late, and these rows name it at the site that launched it.
        if (slow_on && k->t_rec > 0) {
          double q = now_us() - k->t_rec;
          if (q >= slow_ms * 1e3) {
            char aux[320], kn[64], site[64], enq[24];
            snprintf(kn, sizeof kn, "%s", s->name[0] ? s->name : "?");
            fmt_site(k->ret, site, sizeof site);
            fmt_enq(q, enq, sizeof enq);
            snprintf(aux, sizeof aux, "kernel=%.48s strm=%s#%x site=%s dev=%.1f ms%s",
                     kn, kname[kind_of(k->stream)],
                     (unsigned) ((uintptr_t) k->stream) & 0xffffff, site, ms, enq);
            slowlog_l("kernel-queued", q, aux);
          }
        }
      }
    } else if (e != hipSuccess) {
      ours = 1;
      if (evdbg) dprintf(2, "alloc-shim: harvest ev_elapsed -> %d strm=%s cname=%s\n",
                         e, kname[kind_of(k->stream)], k->cname ? k->cname : "k");
    }
    k->used = 0;
    kev_fifo[p] = -1;
    kev_free[nfree_kev++] = idx;
  }
  while (fifo_n && kev_fifo[fifo_head % KEV] < 0) {
    fifo_head = (fifo_head + 1) % KEV;
    fifo_n--;
  }
  if (ours && ev_getlast) ev_getlast();   // consume residue OUR failed event calls just set,
                                          // on this thread, before the app's next getLastError
}

// Drain-order resolution without a second thread: HRX event calls from a thread with no
// device bound fail and leave an invalid-argument error stuck to the device, and the server
// trips its next CUDA_CHECK(cudaGetLastError) (bh2 boot abort, 2026-12-21). Instead the
// harvest rides the app's own polling: during a drain the hosted-wait loops call
// hipEventQuery/hipStreamSynchronize continuously, so a 20 ms throttle on those interposed
// calls resolves brackets in completion order from the app's thread - the same thread v5
// already queried from safely at every launch.
static double last_kh;
static void kev_harvest_throttled(int win) {
  if (!ktime_on || !slow_on) return;
  double t = now_us();
  if (t - last_kh < 20000.0) return;
  last_kh = t;
  pthread_mutex_lock(&lock);
  kev_harvest(win);
  pthread_mutex_unlock(&lock);
}

// Bracket a launch: record on its own stream before the call, and after it. Returns the
// slot, or -1 when the ring is full or the runtime refuses events on that stream.
// Streams currently capturing a graph: set by hipStreamBeginCapture, cleared by
// hipStreamEndCapture. KTIME never brackets these (see kev_take).
#define MAXCAPT 32
static hipStream_t capt[MAXCAPT];
static int ncap;
static void kcapt_add(hipStream_t s) {
  for (int i = 0; i < ncap; i++) if (capt[i] == s) return;
  if (ncap < MAXCAPT) capt[ncap++] = s;
}
static void kcapt_del(hipStream_t s) {
  for (int i = 0; i < ncap; i++) if (capt[i] == s) { capt[i] = capt[--ncap]; return; }
}
static int kcapt_has(hipStream_t s) {
  for (int i = 0; i < ncap; i++) if (capt[i] == s) return 1;
  return 0;
}

// Bracket a launch: record on its own stream before the call, and after it. Returns the
// slot, or -1 when the ring is full or the runtime refuses events on that stream. Never
// bracket a stream that is capturing a graph: an event recorded during capture becomes a
// capture node, and querying it later aborts the server with "operation not permitted on
// an event last recorded in a capturing stream" (both arms, 2026-12-21 window).
static long kev_genc;   // generation stamp: harvest rejects a recycled prev slot

static int kev_slot(hipStream_t stream) {   // caller holds the lock; records the a-event
  if (kcapt_has(stream)) return -1;
  ev_syms();
  if (!ev_create || !ev_record) return -1;
  if (nfree_kev <= 0) { kev_lost++; return -1; }
  int i = kev_free[--nfree_kev];
  kev_t *k = &kev[i];
  if (!k->a && ev_create(&k->a) != hipSuccess) {
    k->a = NULL; kev_lost++; nfree_kev++;
    if (evdbg) dprintf(2, "alloc-shim: kev_slot ev_create(a) failed\n");
    if (ev_getlast) ev_getlast();
    return -1;
  }
  if (!k->b && ev_create(&k->b) != hipSuccess) {
    k->b = NULL; kev_lost++; nfree_kev++;
    if (evdbg) dprintf(2, "alloc-shim: kev_slot ev_create(b) failed\n");
    if (ev_getlast) ev_getlast();
    return -1;
  }
  if (ev_record(k->a, stream) != hipSuccess) {
    kev_lost++; nfree_kev++;
    if (evdbg) dprintf(2, "alloc-shim: kev_slot ev_record(a) failed strm=%s\n",
                       kname[kind_of(stream)]);
    if (ev_getlast) ev_getlast();
    return -1;
  }
  k->t_rec = now_us();
  k->used = 1;
  k->b_rec = 0;
  kev_fifo[(fifo_head + fifo_n) % KEV] = i;
  fifo_n++;
  kev_taken++;
  return i;
}

static int kev_take(int sidx, hipStream_t stream, void * ret) {   // caller holds the lock
  int i = kev_slot(stream);
  if (i < 0) return -1;
  kev_t *k = &kev[i];
  k->cname = NULL;
  k->sym = sidx;
  k->ret = ret;
  k->stream = stream;
  k->gen = ++kev_genc;
  int prev_host = 0;
  double prev_host_us = 0;
  k->prev = klast_slot(stream, i, &prev_host, &prev_host_us);
  // a stream idle > 0.5 s host-side is the server pausing between phases (boot to request);
  // its "gap" is queue residency across that pause, not between-kernel idle: drop the pair
  if (prev_host && now_us() - prev_host_us > 500000.0) k->prev = -1;
  k->prev_gen = k->prev >= 0 ? kev[k->prev].gen : 0;
  return i;
}

static int kev_take_copy(const char * name, size_t bytes, hipStream_t stream, void * ret) {  // lock held
  int i = kev_slot(stream);
  if (i < 0) return -1;
  kev_t *k = &kev[i];
  k->cname = name;
  k->cbytes = bytes;
  k->sym = -1;
  k->ret = ret;
  k->stream = stream;
  k->gen = ++kev_genc;
  k->prev = -1;    // stays out of the klast chain: gsite attribution is launch-site based
  k->prev_gen = 0;
  return i;
}

static void kev_drop(int i, hipStream_t stream) {   // caller holds the lock
  if (!ev_record) return;
  hipError_t r = ev_record(kev[i].b, stream);
  if (r != hipSuccess) {
    if (evdbg) dprintf(2, "alloc-shim: kev_drop ev_record -> %d strm=%s\n",
                       r, kname[kind_of(stream)]);
    if (ev_getlast) ev_getlast();   // our failure, our residue: eat it before the app's next check
    return;
  }
  kev[i].b_rec = 1;
}

// Event wait latency (EVLAT=1). The wait rows say the port's loops call hipEventQuery 8.5x
// more often than stock with single polls up to 0.95 ms: the host spins longer on events that
// resolve late. This measures it directly: stamp each hipEventRecord, and on the query that
// finds the event ready, record record-to-ready latency bucketed by the polling site.
static int evlat_on;
#define EHASH 16384   // open-addressed, power of two; events number ~8k per run
typedef struct { hipEvent_t ev; double t0; void * rec; int pending; } erec_t;
static erec_t erec[EHASH];
#define EVLAT_MAX 512
typedef struct {
  void * ret;
  char module[48];
  char name[96];
  unsigned long off;
  long waits;
  long polls;
  double lat_us;
  double lat_us_max;
  long b[5];   // latency histogram: <100 us, <1 ms, <10 ms, <100 ms, >=100 ms
} wsite_t;
static wsite_t wsite[EVLAT_MAX];
static int nwsite;
static wsite_t rsite[EVLAT_MAX];   // same rows, keyed by the RECORDING site: which event family is late
static int nrsite;

static erec_t * erec_slot(hipEvent_t ev) {   // lock-free best effort: pointer store is atomic enough
  unsigned long h = ((unsigned long) (uintptr_t) ev) >> 6;
  for (unsigned p = 0; p < EHASH; p++) {
    erec_t * s = &erec[(h + p) & (EHASH - 1)];
    if (!s->ev || s->ev == ev) { if (!s->ev) s->ev = ev; return s; }
  }
  return NULL;   // table full
}

static wsite_t * wsite_lookup(wsite_t * tab, int * n, void * ret) {   // lock-free best effort; sites are few and stable
  for (int i = 0; i < *n; i++)
    if (tab[i].ret == ret) return &tab[i];
  if (*n >= EVLAT_MAX) return NULL;
  wsite_t * w = &tab[(*n)++];
  memset(w, 0, sizeof *w);
  w->ret = ret;
  Dl_info info;
  if (dladdr(ret, &info)) {
    w->off = info.dli_fbase ? (unsigned long) ((char *) ret - (char *) info.dli_fbase) : 0;
    const char * base = info.dli_fname ? info.dli_fname : "?";
    const char * slash = strrchr(base, '/');
    snprintf(w->module, sizeof w->module, "%s", slash ? slash + 1 : base);
    snprintf(w->name, sizeof w->name, "%s", info.dli_sname ? info.dli_sname : "?");
  } else {
    snprintf(w->module, sizeof w->module, "?");
    snprintf(w->name, sizeof w->name, "?");
  }
  return w;
}

// called with the result of a real hipEventQuery: count the poll, and when this query is the
// one that finds the event ready, charge the wait to this site. LOCK-FREE on purpose: the port
// polls 38M times per request, and a mutex here would add seconds to the thing being measured.
// Each event is recorded and polled by the same thread in practice, so plain fields with
// release/acquire on the pending flag are enough for numbers this coarse.
static void evlat_note(hipEvent_t event, hipError_t r, void * ret) {
  if (inside) return;
  erec_t * s = erec_slot(event);
  if (!s || !atomic_load_explicit(&s->pending, memory_order_acquire)) return;
  wsite_t * w = wsite_lookup(wsite, &nwsite, ret);
  if (w) w->polls++;                 // spin iterations while the event is still pending
  if (r != hipSuccess) return;
  double lat = now_us() - s->t0;
  atomic_store_explicit(&s->pending, 0, memory_order_release);
  SLOW("event-wait", lat, "ev=%p rec=%p", (void *) event, s->rec);
  if (w) {
    w->waits++;
    w->lat_us += lat;
    if (lat > w->lat_us_max) w->lat_us_max = lat;
  }
  if (s->rec) {                      // charge the same wait to the site that RECORDED the event
    wsite_t * v = wsite_lookup(rsite, &nrsite, s->rec);
    if (v) {
      v->waits++;
      v->lat_us += lat;
      if (lat > v->lat_us_max) v->lat_us_max = lat;
      v->b[lat < 100 ? 0 : lat < 1000 ? 1 : lat < 10000 ? 2 : lat < 100000 ? 3 : 4]++;
    }
  }
}

static void evlat_stamp(hipEvent_t event, void * rec) {   // after a successful hipEventRecord
  if (inside) return;
  inside = 1;
  pthread_mutex_lock(&lock);
  erec_t * s = erec_slot(event);
  if (s) { s->t0 = now_us(); s->rec = rec; s->pending = 1; }
  pthread_mutex_unlock(&lock);
  inside = 0;
}

hipError_t hipMalloc(void **ptr, size_t size) {
  REAL(hipMalloc, (void **, size_t))
  double t0 = now_us();
  hipError_t r = real(ptr, size);
  double us = now_us() - t0;
  if (r == hipSuccess) note(&s_malloc, size, us);
  SLOW("hipMalloc", us, "ptr=%p n=%zu", r == hipSuccess ? *ptr : NULL, size);
  return r;
}

hipError_t hipMallocManaged(void **ptr, size_t size, unsigned flags) {
  REAL(hipMallocManaged, (void **, size_t, unsigned))
  double t0 = now_us();
  hipError_t r = real(ptr, size, flags);
  if (r == hipSuccess) note(&s_managed, size, now_us() - t0);
  return r;
}

hipError_t hipHostMalloc(void **ptr, size_t size, unsigned flags) {
  REAL(hipHostMalloc, (void **, size_t, unsigned))
  double t0 = now_us();
  hipError_t r = real(ptr, size, flags);
  double us = now_us() - t0;
  if (r == hipSuccess) note(&s_hostmalloc, size, us);
  SLOW("hipHostMalloc", us, "ptr=%p n=%zu flags=%u", r == hipSuccess ? *ptr : NULL, size, flags);
  return r;
}

hipError_t hipMallocAsync(void **ptr, size_t size, hipStream_t stream) {
  REAL(hipMallocAsync, (void **, size_t, hipStream_t))
  double t0 = now_us();
  hipError_t r = real(ptr, size, stream);
  if (r == hipSuccess) note(&s_masync, size, now_us() - t0);
  return r;
}

hipError_t hipFree(void *ptr) {
  REAL(hipFree, (void *))
  double t0 = now_us();
  hipError_t r = real(ptr);
  double us = now_us() - t0;
  note(&s_free, 0, us);
  SLOW("hipFree", us, "ptr=%p", ptr);
  return r;
}

hipError_t hipHostFree(void *ptr) {
  REAL(hipHostFree, (void *))
  double t0 = now_us();
  hipError_t r = real(ptr);
  note(&s_hostfree, 0, now_us() - t0);
  return r;
}

hipError_t hipFreeAsync(void *ptr, hipStream_t stream) {
  REAL(hipFreeAsync, (void *, hipStream_t))
  double t0 = now_us();
  hipError_t r = real(ptr, stream);
  note(&s_fasync, 0, now_us() - t0);
  return r;
}

hipError_t hipHostRegister(void *ptr, size_t size, unsigned flags) {
  REAL(hipHostRegister, (void *, size_t, unsigned))
  double t0 = now_us();
  hipError_t r = real(ptr, size, flags);
  if (r == hipSuccess) note(&s_hostreg, size, now_us() - t0);
  return r;
}

hipError_t hipHostUnregister(void *ptr) {
  REAL(hipHostUnregister, (void *))
  double t0 = now_us();
  hipError_t r = real(ptr);
  note(&s_hostunreg, 0, now_us() - t0);
  return r;
}

// Dispatch: this is what a prefill does thousands of times and the earlier shim
// did not see it at all.
hipError_t hipLaunchKernel(const void *func, dim3 grid, dim3 block, void **args,
                           size_t shared, hipStream_t stream) {
  REAL(hipLaunchKernel,
       (const void *, dim3, dim3, void **, size_t, hipStream_t))
  int slot = -1;
  void * lret = __builtin_return_address(0);
  if (ktime_on && (kseq++ % kstride) == 0) {
    pthread_mutex_lock(&lock);
    kev_harvest(128);
    sym_t *s = sym_lookup(func);
    if (s) slot = kev_take((int) (s - sym), stream, lret);
    pthread_mutex_unlock(&lock);
  }
  double t0 = now_us();
  hipError_t r = real(func, grid, block, args, shared, stream);
  double us = now_us() - t0;   // dladdr stays out of the measured window
  if (slot >= 0) {
    pthread_mutex_lock(&lock);
    kev_drop(slot, stream);
    pthread_mutex_unlock(&lock);
  }
  unsigned long long thr = (unsigned long long) grid.x * grid.y * grid.z *
                           block.x * block.y * block.z;
  if (r == hipSuccess)
    note_launch(func, lret, kind_of(stream), thr, us, t0);
  else {
    // name a failed launch once per call site: the app's next getLastError finds it, but only at
    // whatever CUDA_CHECK trips first, which is not where it came from (qsa decode abort, journal 9.122)
    static void * seen[32]; static int nseen = 0;
    int dup = 0;
    for (int i = 0; i < nseen; i++) if (seen[i] == lret) { dup = 1; break; }
    if (!dup && nseen < 32) seen[nseen++] = lret;
    if (!dup) {
      char kn[128] = "?";
      pthread_mutex_lock(&lock);
      sym_t *ks = sym_lookup(func);
      if (ks && ks->name[0]) snprintf(kn, sizeof kn, "%s @0x%lx", ks->name, ks->off);
      pthread_mutex_unlock(&lock);
      dprintf(2, "alloc-shim: launch FAILED rc=%d site=%p kernel=%s grid=(%u,%u,%u) block=(%u,%u,%u) strm=%s\n",
              (int) r, lret, kn, grid.x, grid.y, grid.z, block.x, block.y, block.z, kname[kind_of(stream)]);
    }
  }
  if (slow_on && us >= slow_ms * 1e3) {
    char kn[128] = "?";
    pthread_mutex_lock(&lock);
    sym_t *ks = sym_lookup(func);
    if (ks && ks->name[0]) snprintf(kn, sizeof kn, "%s @0x%lx", ks->name, ks->off);
    pthread_mutex_unlock(&lock);
    slowlogf("hipLaunchKernel", us, "kernel=%s strm=%s grid=(%u,%u,%u) block=(%u,%u,%u)",
             kn, kname[kind_of(stream)], grid.x, grid.y, grid.z, block.x, block.y, block.z);
  }
  return r;
}

hipError_t hipModuleLaunchKernel(hipFunction_t f, unsigned gx, unsigned gy,
                                 unsigned gz, unsigned bx, unsigned by,
                                 unsigned bz, unsigned shared,
                                 hipStream_t stream, void **params, void **extra) {
  REAL(hipModuleLaunchKernel,
       (hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
        unsigned, hipStream_t, void **, void **))
  double t0 = now_us();
  hipError_t r = real(f, gx, gy, gz, bx, by, bz, shared, stream, params, extra);
  if (r == hipSuccess) note(&s_modlaunch, 0, now_us() - t0);
  return r;
}

hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode mode) {
  REAL(hipStreamBeginCapture, (hipStream_t, hipStreamCaptureMode))
  hipError_t r = real(stream, mode);
  if (r == hipSuccess) kcapt_add(stream);
  return r;
}

hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t *graph) {
  REAL(hipStreamEndCapture, (hipStream_t, hipGraph_t *))
  hipError_t r = real(stream, graph);
  kcapt_del(stream);
  return r;
}

hipError_t hipGraphLaunch(hipGraphExec_t exec, hipStream_t stream) {
  REAL(hipGraphLaunch, (hipGraphExec_t, hipStream_t))
  int slot = -1;
  if (ktime_on && (kseq++ % kstride) == 0) {   // graph work never hits hipLaunchKernel
    pthread_mutex_lock(&lock);
    kev_harvest(128);
    slot = kev_take_copy("graphLaunch", 0, stream, __builtin_return_address(0));
    pthread_mutex_unlock(&lock);
  }
  double t0 = now_us();
  hipError_t r = real(exec, stream);
  double us = now_us() - t0;
  if (slot >= 0) {
    pthread_mutex_lock(&lock);
    kev_drop(slot, stream);
    pthread_mutex_unlock(&lock);
  }
  if (r == hipSuccess) note(&s_graphlaunch, 0, us);
  SLOW("hipGraphLaunch", us, "exec=%p strm=%s", (void *) exec, kname[kind_of(stream)]);
  return r;
}

hipError_t hipMemsetAsync(void *dst, int value, size_t size, hipStream_t stream) {
  REAL(hipMemsetAsync, (void *, int, size_t, hipStream_t))
  int slot = -1;
  if (ktime_on && size >= (size_t)256 << 10 && (kseq++ % kstride) == 0) {
    pthread_mutex_lock(&lock);
    kev_harvest(128);
    slot = kev_take_copy("memsetAsync", size, stream, __builtin_return_address(0));
    pthread_mutex_unlock(&lock);
  }
  double t0 = now_us();
  hipError_t r = real(dst, value, size, stream);
  double us = now_us() - t0;
  if (slot >= 0) {
    pthread_mutex_lock(&lock);
    kev_drop(slot, stream);
    pthread_mutex_unlock(&lock);
  }
  if (r == hipSuccess) note(&s_memset, size, us);
  SLOW("hipMemsetAsync", us, "dst=%p n=%zu strm=%s", dst, size, kname[kind_of(stream)]);
  return r;
}

// Copies, tagged by the stream family they were issued on.
hipError_t hipMemcpyAsync(void *dst, const void *src, size_t count,
                          hipMemcpyKind kind, hipStream_t stream) {
  REAL(hipMemcpyAsync, (void *, const void *, size_t, hipMemcpyKind, hipStream_t))
  int slot = -1;
  if (ktime_on && count >= (size_t)256 << 10 && (kseq++ % kstride) == 0) {
    pthread_mutex_lock(&lock);
    kev_harvest(128);
    slot = kev_take_copy("memcpyAsync", count, stream, __builtin_return_address(0));
    pthread_mutex_unlock(&lock);
  }
  double t0 = now_us();
  hipError_t r = real(dst, src, count, kind, stream);
  double us = now_us() - t0;
  if (slot >= 0) {
    pthread_mutex_lock(&lock);
    kev_drop(slot, stream);
    pthread_mutex_unlock(&lock);
  }
  if (r == hipSuccess) note(&s_copy[kind_of(stream)], count, us);
  if (csite_on && r == hipSuccess) csite_note(__builtin_return_address(0), kind_of(stream), count);
  SLOW("hipMemcpyAsync", us, "n=%zu kind=%d dst=%p src=%p strm=%s", count, (int) kind,
       dst, src, kname[kind_of(stream)]);
  return r;
}

hipError_t hipMemcpy2DAsync(void *dst, size_t dpitch, const void *src,
                            size_t spitch, size_t width, size_t height,
                            hipMemcpyKind kind, hipStream_t stream) {
  REAL(hipMemcpy2DAsync,
       (void *, size_t, const void *, size_t, size_t, size_t, hipMemcpyKind,
        hipStream_t))
  int slot = -1;
  if (ktime_on && width * height >= (size_t)256 << 10 && (kseq++ % kstride) == 0) {
    pthread_mutex_lock(&lock);
    kev_harvest(128);
    slot = kev_take_copy("memcpy2DAsync", width * height, stream, __builtin_return_address(0));
    pthread_mutex_unlock(&lock);
  }
  double t0 = now_us();
  hipError_t r = real(dst, dpitch, src, spitch, width, height, kind, stream);
  double us = now_us() - t0;
  if (slot >= 0) {
    pthread_mutex_lock(&lock);
    kev_drop(slot, stream);
    pthread_mutex_unlock(&lock);
  }
  if (r == hipSuccess) {
    note2(&s_copy[kind_of(stream)], &s_memcpy2d, width * height, us);
  }
  SLOW("hipMemcpy2DAsync", us, "w=%zu h=%zu kind=%d strm=%s", width, height, (int) kind,
       kname[kind_of(stream)]);
  return r;
}

hipError_t hipMemcpy(void *dst, const void *src, size_t count, hipMemcpyKind kind) {
  REAL(hipMemcpy, (void *, const void *, size_t, hipMemcpyKind))
  double t0 = now_us();
  hipError_t r = real(dst, src, count, kind);
  double us = now_us() - t0;
  if (r == hipSuccess) note(&s_memcpy_sync, count, us);
  SLOW("hipMemcpy", us, "n=%zu kind=%d dst=%p src=%p", count, (int) kind, dst, src);
  return r;
}

// Stream families, so the copy tagging above knows what it is looking at.
hipError_t hipStreamCreate(hipStream_t *stream) {
  REAL(hipStreamCreate, (hipStream_t *))
  double t0 = now_us();
  hipError_t r = real(stream);
  if (r == hipSuccess && stream && *stream) {
    kind_register(*stream, K_CREATED);
    note(&s_streamcreate, 0, now_us() - t0);
  }
  return r;
}

hipError_t hipStreamCreateWithFlags(hipStream_t *stream, unsigned flags) {
  REAL(hipStreamCreateWithFlags, (hipStream_t *, unsigned))
  double t0 = now_us();
  hipError_t r = real(stream, flags);
  if (r == hipSuccess && stream && *stream) {
    kind_register(*stream, K_CREATED);
    note(&s_streamcreate, 0, now_us() - t0);
  }
  return r;
}

hipError_t hipStreamCreateWithPriority(hipStream_t *stream, unsigned flags,
                                       int priority) {
  REAL(hipStreamCreateWithPriority, (hipStream_t *, unsigned, int))
  double t0 = now_us();
  hipError_t r = real(stream, flags, priority);
  if (r == hipSuccess && stream && *stream) {
    kind_register(*stream, K_PRIORITY);
    note(&s_streamcreate, 0, now_us() - t0);
  }
  return r;
}

// Both outcomes are counted. A caller that asks for a transfer stream and gets an
// error falls back to a copy stream silently, so counting successes alone makes
// "never asked" and "asked and refused" look the same.
hipError_t hipHRXStreamCreateTransfer(hipStream_t *stream, unsigned flags) {
  REAL(hipHRXStreamCreateTransfer, (hipStream_t *, unsigned))
  double t0 = now_us();
  hipError_t r = real(stream, flags);
  if (r == hipSuccess && stream && *stream) {
    kind_register(*stream, K_TRANSFER);
    note(&s_transfercreate, 0, now_us() - t0);
  } else {
    note(&s_transferfail, 0, now_us() - t0);
    if (s_transferfail.calls <= 5) {
      fprintf(stderr, "alloc-shim: hipHRXStreamCreateTransfer -> %s\n", hipGetErrorString(r));
    }
  }
  return r;
}

hipError_t hipStreamDestroy(hipStream_t stream) {
  REAL(hipStreamDestroy, (hipStream_t))
  double t0 = now_us();
  hipError_t r = real(stream);
  if (r == hipSuccess) {
    kind_forget(stream);
    note(&s_streamdestroy, 0, now_us() - t0);
  }
  return r;
}

hipError_t hipStreamSynchronize(hipStream_t stream) {
  REAL(hipStreamSynchronize, (hipStream_t))
  double t0 = now_us();
  hipError_t r = real(stream);
  double us = now_us() - t0;
  note(&s_streamsync, 0, us);
  SLOW("hipStreamSynchronize", us, "strm=%s#%x", kname[kind_of(stream)],
       (unsigned) ((uintptr_t) stream) & 0xffffff);
  kev_harvest_throttled(1024);
  return r;
}

hipError_t hipStreamQuery(hipStream_t stream) {
  REAL(hipStreamQuery, (hipStream_t))
  double t0 = now_us();
  hipError_t r = real(stream);
  note(&s_streamquery, 0, now_us() - t0);
  kev_harvest_throttled(256);
  return r;
}

hipError_t hipDeviceSynchronize(void) {
  REAL(hipDeviceSynchronize, (void))
  double t0 = now_us();
  hipError_t r = real();
  double us = now_us() - t0;
  note(&s_devsync, 0, us);
  SLOW("hipDeviceSynchronize", us, "");
  return r;
}

hipError_t hipEventQuery(hipEvent_t event) {
  REAL(hipEventQuery, (hipEvent_t))
  double t0 = now_us();
  hipError_t r = real(event);
  note(&s_eventquery, 0, now_us() - t0);
  if (evlat_on) evlat_note(event, r, __builtin_return_address(0));
  kev_harvest_throttled(256);
  return r;
}

// ggml creates events through the WithFlags form (DisableTiming); count both forms, and
// count rejections: the port refusing an event would land here, not in the sync counters.
hipError_t hipEventCreate(hipEvent_t *event) {
  REAL(hipEventCreate, (hipEvent_t *))
  double t0 = now_us();
  hipError_t r = real(event);
  note(r == hipSuccess ? &s_eventcreate : &s_eventcreatefail, 0, now_us() - t0);
  return r;
}

hipError_t hipEventCreateWithFlags(hipEvent_t *event, unsigned flags) {
  REAL(hipEventCreateWithFlags, (hipEvent_t *, unsigned))
  double t0 = now_us();
  hipError_t r = real(event, flags);
  note(r == hipSuccess ? &s_eventcreate : &s_eventcreatefail, 0, now_us() - t0);
  return r;
}

hipError_t hipEventDestroy(hipEvent_t event) {
  REAL(hipEventDestroy, (hipEvent_t))
  double t0 = now_us();
  hipError_t r = real(event);
  note(&s_eventdestroy, 0, now_us() - t0);
  return r;
}

hipError_t hipEventSynchronize(hipEvent_t event) {
  REAL(hipEventSynchronize, (hipEvent_t))
  double t0 = now_us();
  hipError_t r = real(event);
  double us = now_us() - t0;
  note(&s_evsync, 0, us);
  SLOW("hipEventSynchronize", us, "ev=%p", (void *) event);
  kev_harvest_throttled(512);
  return r;
}

hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
  REAL(hipEventRecord, (hipEvent_t, hipStream_t))
  double t0 = now_us();
  hipError_t r = real(event, stream);
  note(&s_eventrecord, 0, now_us() - t0);
  if (evlat_on && r == hipSuccess) evlat_stamp(event, __builtin_return_address(0));
  return r;
}

hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned flags) {
  REAL(hipStreamWaitEvent, (hipStream_t, hipEvent_t, unsigned))
  double t0 = now_us();
  hipError_t r = real(stream, event, flags);
  double us = now_us() - t0;
  note(&s_streamwait, 0, us);
  SLOW("hipStreamWaitEvent", us, "strm=%s ev=%p", kname[kind_of(stream)], (void *) event);
  if (slow_on && r == hipSuccess && kind_of(stream) != K_TRANSFER) {
    slowlogf("wait-edge", us, "strm=%s#%x ev=%p", kname[kind_of(stream)],
             (unsigned) ((uintptr_t) stream) & 0xffffff, (void *) event);
  }
  return r;
}

static void row(const char *name, stat_t *s, int sizes) {
  printf("  %-22s calls=%-9ld total=%9.1f ms  avg=%9.2f us  max=%9.1f us\n", name,
         s->calls, s->us_total / 1000.0, s->calls ? s->us_total / s->calls : 0.0,
         s->us_max);
  if (sizes && s->calls) {
    printf("      sizes:");
    for (int i = 0; i < NBUCKET; i++) {
      if (!s->by_bucket[i]) continue;
      size_t e = bucket_edge[i];
      if (e >= (1u << 20)) printf(" <=%zuMB:%ld", e >> 20, s->by_bucket[i]);
      else printf(" <=%zuKB:%ld", e >> 10, s->by_bucket[i]);
    }
    printf("  total_bytes=%zu MB\n", s->bytes >> 20);
  }
}

static void dump(const char *why) {
  if (pthread_mutex_trylock(&lock) != 0) return;  // a dump is best effort
  kev_harvest(KEV);   // one full sweep of the open-bracket fifo: pairs finished by now would
                      // otherwise be dropped from the dump
  printf("\n==== alloc-shim (%s) t=%.1fs ====\n", why, (now_us() - t_load) / 1e6);
  row("hipLaunchKernel", &s_launch, 0);
  row("hipModuleLaunchKernel", &s_modlaunch, 0);
  row("hipGraphLaunch", &s_graphlaunch, 0);
  row("hipMemsetAsync", &s_memset, 1);
  printf("  copies by stream family:\n");
  for (int k = 0; k < K_COUNT; k++) {
    char label[64];
    snprintf(label, sizeof label, "  memcpyAsync %s", kname[k]);
    row(label, &s_copy[k], 1);
  }
  row("hipMemcpy2DAsync", &s_memcpy2d, 1);
  row("hipMemcpy (sync)", &s_memcpy_sync, 1);
  if (csite_on && nc_site) {   // which code copies on GC streams: serialized with kernels under the port (9.92)
    int corder[GSITE_MAX], cn = 0;
    for (int i = 0; i < nc_site; i++)
      if (csite[i].n > 0) corder[cn++] = i;
    for (int i = 1; i < cn; i++) {
      int v = corder[i], j = i - 1;
      while (j >= 0 && csite[corder[j]].bytes < csite[v].bytes) {
        corder[j + 1] = corder[j];
        j--;
      }
      corder[j + 1] = v;
    }
    printf("  copies by CALLING site (fam dflt/creat/prio/xfer/other):\n");
    for (int i = 0; i < cn && i < 14; i++) {
      const csite_t * c = &csite[corder[i]];
      printf("    %s @0x%lx %s n=%ld MB=%.1f fam=%ld %ld %ld %ld %ld\n",
             c->name, c->off, c->module, c->n, (double) c->bytes / (1 << 20),
             c->fam[0], c->fam[1], c->fam[2], c->fam[3], c->fam[4]);
    }
  }
  row("hipMalloc", &s_malloc, 1);
  row("hipFree", &s_free, 0);
  row("hipMallocManaged", &s_managed, 1);
  row("hipMallocAsync", &s_masync, 1);
  row("hipFreeAsync", &s_fasync, 0);
  row("hipHostMalloc", &s_hostmalloc, 1);
  row("hipHostFree", &s_hostfree, 0);
  row("hipHostRegister", &s_hostreg, 1);
  row("hipHostUnregister", &s_hostunreg, 0);
  row("hipStreamCreate*", &s_streamcreate, 0);
  row("hipHRXStreamCreateTransfer", &s_transfercreate, 0);
  row("  ...rejected", &s_transferfail, 0);
  row("hipStreamDestroy", &s_streamdestroy, 0);
  row("hipStreamSynchronize", &s_streamsync, 0);
  row("hipStreamQuery", &s_streamquery, 0);
  row("hipDeviceSynchronize", &s_devsync, 0);
  row("hipEventSynchronize", &s_evsync, 0);
  row("hipEventQuery", &s_eventquery, 0);
  row("hipEventCreate*", &s_eventcreate, 0);
  row("  ...rejected", &s_eventcreatefail, 0);
  row("hipEventDestroy", &s_eventdestroy, 0);
  row("hipEventRecord", &s_eventrecord, 0);
  row("hipStreamWaitEvent", &s_streamwait, 0);
  printf("  dispatch by stream family:\n");
  for (int k = 0; k < K_COUNT; k++) {
    char label[64];
    snprintf(label, sizeof label, "  launch %s", kname[k]);
    row(label, &s_launch_k[k], 0);
  }
  printf("  kernel launches by symbol (all, most calls first):\n");
  int order[MAXSYM], n = 0;
  for (int i = 0; i < nsym; i++) order[n++] = i;
  for (int i = 1; i < n; i++) {           // insertion sort, n is at most MAXSYM
    int v = order[i], j = i - 1;
    while (j >= 0 && sym[order[j]].st.calls < sym[v].st.calls) {
      order[j + 1] = order[j];
      j--;
    }
    order[j + 1] = v;
  }
  double est_total_ms = 0.0;
  for (int i = 0; i < n; i++) {
    const sym_t *s = &sym[order[i]];
    double dev_avg = s->dev_n ? s->dev_us / s->dev_n : 0.0;
    if (s->dev_n) est_total_ms += dev_avg * s->st.calls / 1000.0;
    printf("    %s +0x%lx @0x%lx %s calls=%ld threads=%zu avg_thr=%zu total=%.1f ms avg=%.2f us max=%.1f us\n",
           s->name, s->delta, s->off, s->module, s->st.calls, s->st.bytes,
           s->st.calls ? s->st.bytes / (size_t) s->st.calls : 0, s->st.us_total / 1e3,
           s->st.calls ? s->st.us_total / s->st.calls : 0.0, s->st.us_max);
    if (s->dev_n) {
      printf("        device: sampled=%ld avg=%.3f ms max=%.3f ms  est over %ld calls = %.1f ms\n",
             s->dev_n, dev_avg / 1000.0, s->dev_us_max / 1000.0, s->st.calls,
             dev_avg * s->st.calls / 1000.0);
    }
  }
  printf("  distinct launch symbols: %d\n", nsym);
  if (ktime_on) {
    printf("  on-device sampling: stride=1/%ld bracketed=%ld harvested=%ld no-slot=%ld\n",
           kstride, kev_taken, kev_done, kev_lost);
    printf("  estimated device ms in sampled kernel work = %.1f (sum of per-symbol estimates)\n",
           est_total_ms);
  }
  if (ktime_on && ng_site) {   // the deficit shape: device idle between consecutive bracketed launches
    int gorder[GSITE_MAX], gn = 0;
    for (int i = 0; i < ng_site; i++)
      if (gsite[i].n > 0) gorder[gn++] = i;
    for (int i = 1; i < gn; i++) {
      int v = gorder[i], j = i - 1;
      while (j >= 0 && gsite[gorder[j]].us < gsite[v].us) {
        gorder[j + 1] = gorder[j];
        j--;
      }
      gorder[j + 1] = v;
    }
    printf("  device idle between sampled launches on the same stream (total %.1f ms):\n",
           gap_dev_us / 1e3);
    for (int i = 0; i < gn && i < 14; i++) {
      const gsite_t * g = &gsite[gorder[i]];
      printf("    %s @0x%lx %s n=%ld sum=%.1f ms avg=%.0f us max=%.1f ms\n",
             g->name, g->off, g->module, g->n, g->us / 1e3,
             g->us / (double) g->n, g->us_max / 1e3);
    }
  }
  printf("  launch sites (all, most calls first):\n");
  int sorder[MAXSITE], sn = 0;
  for (int i = 0; i < nsite; i++) sorder[sn++] = i;
  for (int i = 1; i < sn; i++) {
    int v = sorder[i], j = i - 1;
    while (j >= 0 && site[sorder[j]].st.calls < site[v].st.calls) {
      sorder[j + 1] = sorder[j];
      j--;
    }
    sorder[j + 1] = v;
  }
  for (int i = 0; i < sn; i++) {
    const site_t *w = &site[sorder[i]];
    printf("    %s @0x%lx %s calls=%ld threads=%zu avg_thr=%zu total=%.1f ms avg=%.2f us max=%.1f us\n",
           w->name, w->off, w->module, w->st.calls, w->st.bytes,
           w->st.calls ? w->st.bytes / (size_t) w->st.calls : 0, w->st.us_total / 1e3,
           w->st.calls ? w->st.us_total / w->st.calls : 0.0, w->st.us_max);
  }
  printf("  distinct launch sites: %d\n", nsite);
  if (gap_on) {   // host gaps by site, largest sum first: who owns the time between launches
    int gorder[MAXSITE], gn = 0;
    for (int i = 0; i < nsite; i++)
      if (site[i].gap_us > 5000.0) gorder[gn++] = i;
    for (int i = 1; i < gn; i++) {
      int v = gorder[i], j = i - 1;
      while (j >= 0 && site[gorder[j]].gap_us < site[v].gap_us) {
        gorder[j + 1] = gorder[j];
        j--;
      }
      gorder[j + 1] = v;
    }
    printf("  host gaps between launches, by later site (sum > 5 ms):\n");
    for (int i = 0; i < gn; i++) {
      const site_t *w = &site[gorder[i]];
      printf("    %s @0x%lx %s gaps=%ld sum=%.1f ms avg=%.0f us max=%.1f ms\n",
             w->name, w->off, w->module, w->gap_calls, w->gap_us / 1e3,
             w->gap_us / (double) w->gap_calls, w->gap_us_max / 1e3);
    }
  }
  if (evlat_on) {   // record-to-ready latency by polling site: which waits resolve late
    int worder[EVLAT_MAX], wn = 0;
    for (int i = 0; i < nwsite; i++)
      if (wsite[i].waits > 0) worder[wn++] = i;
    for (int i = 1; i < wn; i++) {
      int v = worder[i], j = i - 1;
      while (j >= 0 && wsite[worder[j]].lat_us < wsite[v].lat_us) {
        worder[j + 1] = worder[j];
        j--;
      }
      worder[j + 1] = v;
    }
    printf("  event wait latency by polling site (record to ready):\n");
    for (int i = 0; i < wn && i < 14; i++) {
      const wsite_t * w = &wsite[worder[i]];
      printf("    %s @0x%lx %s waits=%ld polls=%ld sum=%.1f ms avg=%.0f us max=%.1f ms\n",
             w->name, w->off, w->module, w->waits, w->polls, w->lat_us / 1e3,
             w->lat_us / (double) w->waits, w->lat_us_max / 1e3);
    }
    // which event FAMILY resolves late, and whether it is a uniform shift or a tail of huge
    // waits: charge each resolved wait to the site whose hipEventRecord stamped it
    int rorder[EVLAT_MAX], rn = 0;
    for (int i = 0; i < nrsite; i++)
      if (rsite[i].waits > 0) rorder[rn++] = i;
    for (int i = 1; i < rn; i++) {
      int v = rorder[i], j = i - 1;
      while (j >= 0 && rsite[rorder[j]].lat_us < rsite[v].lat_us) {
        rorder[j + 1] = rorder[j];
        j--;
      }
      rorder[j + 1] = v;
    }
    printf("  event wait latency by RECORDING site (hist <100us,<1ms,<10ms,<100ms,>=100ms):\n");
    for (int i = 0; i < rn && i < 14; i++) {
      const wsite_t * w = &rsite[rorder[i]];
      printf("    %s @0x%lx %s waits=%ld sum=%.1f ms avg=%.0f us max=%.1f ms hist=%ld %ld %ld %ld %ld\n",
             w->name, w->off, w->module, w->waits, w->lat_us / 1e3,
             w->lat_us / (double) w->waits, w->lat_us_max / 1e3,
             w->b[0], w->b[1], w->b[2], w->b[3], w->b[4]);
    }
  }
  if (slow_on && nslow) {   // one long stall as a call sequence, append order
    printf("  slow calls >= %.0f ms (%d rows):\n", slow_ms, nslow);
    for (int i = 0; i < nslow; i++) printf("    %s\n", slow[i]);
  }
  printf("  streams registered: %d\n", nreg);
  printf("==== alloc-shim end ====\n");
  fflush(stdout);
  pthread_mutex_unlock(&lock);
}

static void reset(void) {
  if (pthread_mutex_trylock(&lock) != 0) return;
  stat_t *all[] = {&s_malloc, &s_free, &s_managed, &s_hostmalloc, &s_hostfree,
                   &s_masync, &s_fasync, &s_hostreg, &s_hostunreg, &s_launch,
                   &s_modlaunch, &s_graphlaunch, &s_memset, &s_memcpy_sync,
                   &s_memcpy2d, &s_streamsync, &s_streamquery, &s_devsync,
                   &s_evsync, &s_eventrecord, &s_streamwait, &s_streamcreate,
                   &s_streamdestroy, &s_transfercreate, &s_transferfail,
                   &s_eventquery, &s_eventcreate, &s_eventcreatefail, &s_eventdestroy};
  for (size_t i = 0; i < sizeof all / sizeof *all; i++) memset(all[i], 0, sizeof **all);
  for (int k = 0; k < K_COUNT; k++) memset(&s_copy[k], 0, sizeof s_copy[k]);
  for (int k = 0; k < K_COUNT; k++) memset(&s_launch_k[k], 0, sizeof s_launch_k[k]);
  nsym = 0;
  nsite = 0;
  gap_gen++;   // threads skip their first delta after this
  memset(erec, 0, sizeof erec);
  nwsite = 0;
  nrsite = 0;
  memset(gsite, 0, sizeof gsite);
  ng_site = 0;
  gap_dev_us = 0;
  memset(csite, 0, sizeof csite);
  nc_site = 0;
  nslow = 0;
  // sym[] is about to be refilled, so in-flight sample slots must be dropped, not harvested
  for (int i = 0; i < KEV; i++) kev[i].used = 0;
  printf("\n==== alloc-shim: counters reset ====\n");
  fflush(stdout);
  pthread_mutex_unlock(&lock);
}

static void on_usr1(int sig) { (void)sig; dump("SIGUSR1"); }
static void on_usr2(int sig) { (void)sig; reset(); }

__attribute__((constructor)) static void init(void) {
  pthread_mutexattr_t at;
  pthread_mutexattr_init(&at);
  pthread_mutexattr_settype(&at, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&lock, &at);
  pthread_mutexattr_destroy(&at);
  t_load = now_us();
  signal(SIGUSR1, on_usr1);
  signal(SIGUSR2, on_usr2);
  const char *e = getenv("KTIME");
  ktime_on = e && e[0] == '1';
  e = getenv("GAP");
  gap_on = e && e[0] == '1';
  e = getenv("EVLAT");
  evlat_on = e && e[0] == '1';
  e = getenv("CSITE");
  csite_on = e && e[0] == '1';
  e = getenv("SLOWLOG");
  if (e && atof(e) > 0) { slow_ms = atof(e); slow_on = 1; }
  e = getenv("EVDEBUG");
  evdbg = e && e[0] == '1';
  e = getenv("KTIME_EVERY");
  if (e && atol(e) > 0) kstride = atol(e);
  for (int i = 0; i < KEV; i++) kev_free[i] = i;
  nfree_kev = KEV;
  memset(kev_fifo, 0xff, sizeof kev_fifo);
  fprintf(stderr, "alloc-shim: interposing HIP dispatch, copy and allocation calls\n");
  if (ktime_on)
    fprintf(stderr, "alloc-shim: on-device kernel time on, 1 launch in %ld bracketed\n",
            kstride);
}

__attribute__((destructor)) static void fini(void) { dump("exit"); }
