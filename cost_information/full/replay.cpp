// Specialized unit-sized, TTL-free oracleGeneral replay. Semantics follow
// libCacheSim/cache/eviction/S4FIFO/S4FIFO.c in the pinned model source.
// Only the active FIFO queues are stored; neither requests nor all distinct
// IDs are materialized. Timing, ID and miss counters are 64-bit.
#include <algorithm>
#include <array>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include <zstd.h>
#include "cache/eviction/S4FIFO/S4FIFO_predictor.c"
#include "actions.h"

using U = uint64_t;
using Id = uint32_t; // one-based slot in a single cache
static void check(bool ok, const char *why) {
  if (!ok) { std::fprintf(stderr, "replay: %s\n", why); std::exit(1); }
}
static U number(const char *s) {
  char *end;
  errno=0;
  U x=std::strtoull(s,&end,10);
  check(*s>='0' && *s<='9' && !*end && !errno, "expected a nonnegative integer");
  return x;
}
static inline U hash_id(U x) {
  x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
  x=(x^(x>>27))*0x94d049bb133111ebULL;
  return x^(x>>31);
}
enum Kind : uint8_t { SMALL, MAIN, GHOST };
struct Queue { Id head=0, tail=0, size=0; U seq=0; };
struct Node {
  U key, stamp;
  Id prev, next, link;
  Kind kind;
  uint8_t freq, bucket;
};
struct Key { U key, hash; };

class Cache {
  const U cap, main_target, ghost_target, slots;
  const int promotion;
  const bool skip;
  Id mask=0, free_head=0, allocated=0;
  bool evicting=false;
  Node *v;
  Id *table;
  Queue q[3];
  S4FIFO_feature_collector_t fc{};
  Id find(Key z) const {
    Id id=table[z.hash&mask];
    while (id && v[id].key!=z.key) id=v[id].link;
    return id;
  }
  Id add(Key z) {
    Id id=free_head;
    if (id) free_head=v[id].link;
    else {
      check(allocated<slots,"slot capacity exceeded");
      id=++allocated;
    }
    Id &root=table[z.hash&mask];
    v[id].key=z.key;
    v[id].link=root;
    root=id;
    return id;
  }
  void release(Id id) {
    Id *p=&table[hash_id(v[id].key)&mask];
    while (*p!=id) p=&v[*p].link;
    *p=v[id].link;
    v[id].link=free_head;
    free_head=id;
  }
  void unlink(Id id) {
    const Node &n=v[id];
    Queue &a=q[n.kind];
    if (n.prev) v[n.prev].next=n.next;
    else a.head=n.next;
    if (n.next) v[n.next].prev=n.prev;
    else a.tail=n.prev;
    --a.size;
  }
  template<bool Track>
  void append(Kind kind, Id id, uint8_t freq=0) {
    Node &n=v[id];
    Queue &a=q[kind];
    n.kind=kind; n.freq=freq;
    n.prev=a.tail; n.next=0;
    if (a.tail) v[a.tail].next=id;
    else a.head=id;
    a.tail=id; ++a.size;
    n.stamp=a.seq++;
    if constexpr (Track) {
      if (kind==SMALL) {
        S4FIFO_feature_collector_record_insert_small(&fc,n.stamp);
        S4FIFO_feature_collector_record_unique(&fc);
      } else if (kind==MAIN)
        S4FIFO_feature_collector_record_insert_main(&fc,n.stamp);
      else {
        n.bucket=S4FIFO_feature_collector_record_insert_ghost(&fc,n.stamp);
        S4FIFO_feature_collector_record_one_hit(&fc);
      }
    }
  }
  template<bool Track>
  void evict() {
    evicting=true;
    if (q[MAIN].size<=main_target) {
      // Stay in the small eviction loop even if a promotion temporarily
      // pushes main above its target. This matches S4FIFO_evict_small.
      while (Id id=q[SMALL].head) {
        unlink(id);
        if (v[id].freq>=promotion) {
          append<Track>(MAIN,id);
          continue;
        }
        if (ghost_target) {
          if (q[GHOST].size==ghost_target) {
            Id tail=q[GHOST].head;
            unlink(tail); release(tail);
          }
          append<Track>(GHOST,id);
        } else release(id);
        return;
      }
    }
    for (;;) {
      Id id=q[MAIN].head;
      unlink(id);
      if (!v[id].freq) { release(id); return; }
      append<Track>(MAIN,id,v[id].freq-1);
    }
  }
  template<bool Track>
  void access(Key z) {
    if constexpr (Track) S4FIFO_feature_collector_record_request(&fc);
    Id id=find(z);
    if (id && v[id].kind!=GHOST) {
      Node &n=v[id];
      // The only uses of freq are threshold comparisons (<=2) and
      // min(freq,3)-1 at main reinsertion, so early saturation is exact.
      if (n.kind==MAIN || !skip || q[SMALL].seq-n.stamp>=q[SMALL].size/4)
        n.freq=std::min<int>(3,n.freq+1);
      if constexpr (Track) {
        if (n.kind==SMALL)
          S4FIFO_feature_collector_record_hit_small(&fc,n.stamp,q[SMALL].seq);
        else S4FIFO_feature_collector_record_hit_main(&fc,n.stamp,q[MAIN].seq);
      }
      return;
    }
    ++misses;
    if (id) {
      if constexpr (Track) {
        S4FIFO_feature_collector_record_hit_ghost(&fc,v[id].stamp,v[id].bucket,q[GHOST].seq);
        S4FIFO_feature_collector_record_ghost_removal(&fc);
      }
      unlink(id);
    }
    if (q[SMALL].size+q[MAIN].size==cap) evict<Track>();
    bool main=id || (!evicting && q[SMALL].size>=cap-main_target);
    if (!id) id=add(z);
    append<Track>(main?MAIN:SMALL,id);
  }
  void fifo(Key z) {
    if (find(z)) return;
    ++misses;
    if (q[MAIN].size==cap) {
      Id old=q[MAIN].head;
      unlink(old); release(old);
    }
    append<false>(MAIN,add(z));
  }
public:
  U misses=0;
  Cache(U cap_, S4FIFOConfigEntry a, U cut=0, const Cache *prefix=nullptr)
    :cap(cap_),main_target(cap-U(cap*a.small_size_ratio)),
     // For tauG=1, ghost entries never affect data admission or promotion.
     // After the prefix there is no collection, so elide these ghost queues.
     ghost_target(a.ghost_to_main_threshold?0:U(cap*a.ghost_size_ratio)),
     slots(cap+ghost_target),promotion(a.move_to_main_threshold),skip(a.small_skip_ratio>0) {
    check(slots<UINT32_MAX, "cache too large for 32-bit active slot index");
    U count=1;
    while (count<slots) count*=2;
    mask=Id(count-1);
    table=static_cast<Id*>(std::calloc(count,sizeof(Id)));
    v=static_cast<Node*>(std::calloc(slots+1,sizeof(Node)));
    check(table && v,"allocation failed");
    if (cut) S4FIFO_feature_collector_init(&fc,cap,cap-main_target,main_target,
        ghost_target,S4FIFO_FEATURE_DEFAULT_BUCKETS,cut/2);
    if (prefix) {
      misses=prefix->misses;
      evicting=prefix->evicting;
      for (Kind kind:{SMALL,MAIN,GHOST}) {
        if (kind==GHOST && !ghost_target) continue;
        // The live small-queue insertions form a contiguous suffix. Rebase
        // stamps at zero while retaining their exact ages and FIFO ordering.
        for (Id id=prefix->q[kind].head; id; id=prefix->v[id].next) {
          const Node &n=prefix->v[id];
          append<false>(kind,add({n.key,hash_id(n.key)}),n.freq);
        }
        check(q[kind].size==prefix->q[kind].size,"prefix copy failed");
      }
    }
  }
  Cache(const Cache&)=delete;
  ~Cache(){ std::free(v); std::free(table); }
  void snapshot(double *features,U cut) {
    S4FIFO_feature_vector_t fv{};
    S4FIFO_feature_collector_get_features(&fc,&fv);
    check(U(fv.total_requests)==cut && U(fv.hits_small+fv.hits_main)==cut-misses,
          "prefix count mismatch");
    // Bypass only the inference guard; even 0-hit prefixes are legitimate.
    s4fifo_prepare_model_input73(&fv,features);
  }
  template<int Mode> void run(const Key *buf,size_t n) {
    for (size_t i=0;i<n;++i) {
      if (i+16<n) __builtin_prefetch(&table[buf[i+16].hash&mask]);
      if constexpr (Mode==0) fifo(buf[i]);
      else access<Mode==1>(buf[i]);
    }
  }
};

int main(int argc,char **argv) {
  check(argc==4||argc==6,"usage: replay PATH CAPACITY TOTAL [first last]");
  U cap=number(argv[2]),total=number(argv[3]),cut=total/5;
  U first=argc==4?0:number(argv[4]),last=argc==4?17:number(argv[5]);
  check(cap>=100 && cap<UINT32_MAX && cut>0 && total<=INT64_MAX,"invalid capacity or total");
  check(first<=last && last<18,"invalid action range");
  FILE *in=std::fopen(argv[1],"rb");
  check(in,"opening trace failed");
  ZSTD_DCtx *dc=ZSTD_createDCtx();
  check(dc,"zstd setup failed");
  Cache fifo(cap,{0,0,1,0,0});
  std::unique_ptr<Cache> prefix(new Cache(cap,{0.10,2,0,0.9,0},cut));
  std::array<std::unique_ptr<Cache>,18> sims;
  double features[73]{};
  U used=0,prefix_misses=0;
  auto consume=[&](const Key *buf,size_t n){
    check(n<=total-used,"more requests than declared");
    fifo.run<0>(buf,n);
    if (used<cut) {
      size_t warm=std::min<U>(cut-used,n);
      prefix->run<1>(buf,warm);
      used+=warm; buf+=warm; n-=warm;
      if (used==cut) {
        prefix->snapshot(features,cut);
        prefix_misses=prefix->misses;
        for (U j=first;j<=last;++j) sims[j].reset(new Cache(cap,actions[j],0,prefix.get()));
        prefix.reset();
      }
    }
    if (n) for (U j=first;j<=last;++j) sims[j]->run<2>(buf,n);
    used+=n;
  };
  constexpr size_t N=8192;
  std::array<Key,N> keys;
  std::array<unsigned char,N*24> bytes;
  std::array<unsigned char,131072> compressed;
  size_t remain=0,hint=1;
  while (size_t len=std::fread(compressed.data(),1,compressed.size(),in)) {
    ZSTD_inBuffer ib{compressed.data(),len,0};
    while (ib.pos<ib.size) {
      ZSTD_outBuffer ob{bytes.data(),bytes.size(),remain};
      hint=ZSTD_decompressStream(dc,&ob,&ib);
      check(!ZSTD_isError(hint),ZSTD_getErrorName(hint));
      size_t n=0,offset=0;
      for (;offset+24<=ob.pos;offset+=24) {
        U key; uint32_t size;
        std::memcpy(&key,bytes.data()+offset+4,8);
        std::memcpy(&size,bytes.data()+offset+12,4);
        if (size) keys[n++]={key,hash_id(key)};
      }
      consume(keys.data(),n);
      remain=ob.pos-offset;
      if (remain) std::memmove(bytes.data(),bytes.data()+offset,remain);
    }
  }
  check(!std::ferror(in) && hint==0 && remain==0 && used==total,"truncated stream or request count mismatch");
  std::fclose(in); ZSTD_freeDCtx(dc);
  std::printf("PREFIX %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",cut,prefix_misses,fifo.misses);
  std::printf("FEATURES");
  for (double x:features) { check(std::isfinite(x),"non-finite feature"); std::printf(" %.17g",x); }
  std::puts("");
  for (U j=first;j<=last;++j)
    std::printf("ACTION %" PRIu64 " %" PRIu64 "\n",j,sims[j]->misses);
}
