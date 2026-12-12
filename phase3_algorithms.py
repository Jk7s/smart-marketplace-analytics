"""Phase 3 probabilistic data structures for Marketly.

Implementations are educational, deterministic where seeded, and expose exact
oracles in the UI/tests. Approximate answers must never replace authoritative
catalogue/database checks.
"""
from __future__ import annotations
import hashlib, math, random, re
from collections import Counter
from dataclasses import dataclass

def _hash64(value, seed=0):
    raw = f"{seed}:{value}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "big")

def _tokens(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())

# L13: Bloom-family membership filters
class BloomFilter:
    def __init__(self, capacity, false_positive_rate=0.01):
        if capacity <= 0 or not 0 < false_positive_rate < 1:
            raise ValueError("capacity must be positive and false-positive rate in (0,1)")
        self.capacity = int(capacity)
        self.error_rate = float(false_positive_rate)
        self.bit_count = max(1, math.ceil(-self.capacity*math.log(self.error_rate)/(math.log(2)**2)))
        self.hash_count = max(1, round(self.bit_count/self.capacity*math.log(2)))
        self.bits = bytearray((self.bit_count+7)//8)
        self.count = 0
    def _positions(self, item):
        h1, h2 = _hash64(item, 1), _hash64(item, 2) | 1
        for i in range(self.hash_count):
            yield (h1+i*h2) % self.bit_count
    def add(self, item):
        for p in self._positions(item): self.bits[p//8] |= 1 << (p%8)
        self.count += 1
    def __contains__(self, item):
        return all(self.bits[p//8] & (1 << (p%8)) for p in self._positions(item))
    @property
    def memory_bytes(self): return len(self.bits)
    @property
    def theoretical_fpr(self): return (1-math.exp(-self.hash_count*self.count/self.bit_count))**self.hash_count
    def observed_fpr(self, absent_items):
        items=list(absent_items)
        return sum(x in self for x in items)/len(items) if items else 0.0

class ScalableBloomFilter:
    def __init__(self, initial_capacity=100, error_rate=0.01, growth=2):
        if growth < 2: raise ValueError("growth must be >= 2")
        self.initial_capacity, self.error_rate, self.growth = initial_capacity, error_rate, growth
        self.filters=[]
    def add(self, item):
        if not self.filters or self.filters[-1].count >= self.filters[-1].capacity:
            idx=len(self.filters)
            self.filters.append(BloomFilter(self.initial_capacity*self.growth**idx,
                                            self.error_rate/(2**(idx+1))))
        self.filters[-1].add(item)
    def __contains__(self,item): return any(item in f for f in self.filters)
    @property
    def memory_bytes(self): return sum(f.memory_bytes for f in self.filters)

class CountingBloomFilter:
    def __init__(self, capacity, false_positive_rate=0.01, counter_max=15):
        base=BloomFilter(capacity,false_positive_rate)
        self.bit_count,self.hash_count=base.bit_count,base.hash_count
        self.counters=[0]*self.bit_count
        self.counter_max=counter_max
    def _positions(self,item):
        h1,h2=_hash64(item,3),_hash64(item,4)|1
        for i in range(self.hash_count): yield (h1+i*h2)%self.bit_count
    def add(self,item):
        for p in self._positions(item):
            if self.counters[p] < self.counter_max: self.counters[p]+=1
    def remove(self,item):
        positions=list(self._positions(item))
        if not all(self.counters[p]>0 for p in positions): return False
        for p in positions: self.counters[p]-=1
        return True
    def __contains__(self,item): return all(self.counters[p]>0 for p in self._positions(item))
    @property
    def memory_bytes(self): return self.bit_count*2  # illustrative 16-bit counters

class CuckooFilter:
    def __init__(self, capacity=128, bucket_size=4, max_kicks=500, fingerprint_bits=12, seed=7):
        self.bucket_count=max(2, math.ceil(capacity/bucket_size))
        self.bucket_size,self.max_kicks,self.fingerprint_bits=bucket_size,max_kicks,fingerprint_bits
        self.buckets=[[] for _ in range(self.bucket_count)]
        self.rng=random.Random(seed); self.size=0; self.trace=[]
    def _fp(self,item): return max(1,_hash64(item,10)&((1<<self.fingerprint_bits)-1))
    def _indices(self,item):
        fp=self._fp(item); i1=_hash64(item,11)%self.bucket_count
        i2=(i1 ^ (_hash64(fp,12)%self.bucket_count))%self.bucket_count
        return fp,i1,i2
    def __contains__(self,item):
        fp,a,b=self._indices(item)
        return fp in self.buckets[a] or fp in self.buckets[b]
    def add(self,item):
        fp,a,b=self._indices(item)
        if fp in self.buckets[a] or fp in self.buckets[b]: return True
        for idx in (a,b):
            if len(self.buckets[idx])<self.bucket_size:
                self.buckets[idx].append(fp); self.size+=1
                self.trace.append({"operation":"insert","fingerprint":fp,"bucket":idx,"result":"direct"})
                return True
        idx=self.rng.choice([a,b]); cur=fp
        for kick in range(self.max_kicks):
            slot=self.rng.randrange(len(self.buckets[idx]))
            moving=cur
            evicted=self.buckets[idx][slot]
            self.buckets[idx][slot],cur=cur,self.buckets[idx][slot]
            self.trace.append({"operation":"relocate","kick":kick+1,"from_bucket":idx,
                               "evicted_fingerprint":evicted,"inserted_fingerprint":moving})
            idx=(idx ^ (_hash64(cur,12)%self.bucket_count))%self.bucket_count
            if len(self.buckets[idx])<self.bucket_size:
                self.buckets[idx].append(cur); self.size+=1
                self.trace.append({"operation":"insert","fingerprint":cur,"bucket":idx,"result":"after relocation"})
                return True
        self.trace.append({"operation":"insert","fingerprint":fp,"result":"failed after max kicks"})
        return False
    def remove(self,item):
        fp,a,b=self._indices(item)
        for idx in (a,b):
            if fp in self.buckets[idx]:
                self.buckets[idx].remove(fp); self.size-=1
                self.trace.append({"operation":"delete","fingerprint":fp,"bucket":idx,"result":"removed"})
                return True
        self.trace.append({"operation":"delete","fingerprint":fp,"result":"not found"})
        return False
    @property
    def memory_bytes(self): return math.ceil(self.bucket_count*self.bucket_size*self.fingerprint_bits/8)

# L14: HyperLogLog
class HyperLogLog:
    def __init__(self, precision=10, seed=21):
        if not 4 <= precision <= 16: raise ValueError("precision must be between 4 and 16")
        self.precision=precision; self.seed=seed; self.m=1<<precision; self.registers=[0]*self.m
    def add(self,value):
        x=_hash64(value,self.seed); idx=x>>(64-self.precision)
        remainder=(x<<self.precision)&((1<<64)-1)
        rank=(64-self.precision+1) if remainder==0 else (64-remainder.bit_length()+1)
        self.registers[idx]=max(self.registers[idx],rank)
    def update(self,values):
        for v in values:self.add(v)
    def estimate(self):
        m=self.m
        alpha=0.7213/(1+1.079/m)
        raw=alpha*m*m/sum(2.0**(-r) for r in self.registers)
        zeros=self.registers.count(0)
        if raw <= 2.5*m and zeros: raw=m*math.log(m/zeros)
        # Large-range correction for a 64-bit hash space.
        two64=2.0**64
        if raw > two64/30: raw=-two64*math.log1p(-raw/two64)
        return max(0.0,raw)
    def merge(self,other):
        if self.precision!=other.precision or self.seed!=other.seed: raise ValueError("HLL precision and hash seed must match to merge")
        self.registers=[max(a,b) for a,b in zip(self.registers,other.registers)]
        return self
    @property
    def memory_bytes(self): return self.m # one byte/register estimate

# L15: Count-Min Sketch
class CountMinSketch:
    def __init__(self,epsilon=0.01,delta=0.01):
        if not 0<epsilon<1 or not 0<delta<1: raise ValueError("epsilon and delta must be in (0,1)")
        self.epsilon,self.delta=epsilon,delta
        self.width=math.ceil(math.e/epsilon); self.depth=math.ceil(math.log(1/delta))
        self.table=[[0]*self.width for _ in range(self.depth)]
        self.total=0
    def _indices(self,item):
        for row in range(self.depth): yield _hash64(item,100+row)%self.width
    def add(self,item,count=1):
        if count<0: raise ValueError("Count-Min Sketch supports nonnegative updates only")
        for row,col in enumerate(self._indices(item)): self.table[row][col]+=count
        self.total+=count
    def estimate(self,item): return min(self.table[row][col] for row,col in enumerate(self._indices(item)))
    @property
    def memory_bytes(self): return self.width*self.depth*8

# L16: compact t-digest style centroid summary
@dataclass
class Centroid:
    mean: float
    weight: int

class TDigest:
    """Small educational centroid digest; empirical approximation, not a strict bound."""
    def __init__(self,compression=100):
        if compression<10: raise ValueError("compression must be >= 10")
        self.compression=float(compression); self.centroids=[]; self.n=0
    def update(self,value):
        x=float(value)
        if not math.isfinite(x): raise ValueError("values must be finite")
        self.centroids.append(Centroid(x,1)); self.n+=1
        if len(self.centroids)>max(20,int(self.compression*8)): self.compress()
    def batch_update(self,values):
        for v in values:self.update(v)
        self.compress()
    def compress(self):
        if len(self.centroids)<2:return
        ordered=sorted(self.centroids,key=lambda c:c.mean)
        out=[]; cumulative=0
        for c in ordered:
            if not out: out.append(Centroid(c.mean,c.weight)); continue
            last=out[-1]; q=(cumulative+last.weight/2)/max(1,self.n)
            # Smaller clusters in the tails, larger clusters near the median.
            limit=max(1,int(4*self.n*q*(1-q)/self.compression))
            if last.weight+c.weight<=limit:
                total=last.weight+c.weight
                last.mean=(last.mean*last.weight+c.mean*c.weight)/total
                last.weight=total
            else:
                cumulative+=last.weight; out.append(Centroid(c.mean,c.weight))
        self.centroids=out
    def quantile(self,q):
        if not 0<=q<=1: raise ValueError("q must be in [0,1]")
        if not self.centroids:return 0.0
        self.compress()
        target=q*(self.n-1); cumulative=0
        for i,c in enumerate(self.centroids):
            center=cumulative+(c.weight-1)/2
            if target<=center or i==len(self.centroids)-1:
                if i==0 or i==len(self.centroids)-1:return c.mean
                prev=self.centroids[i-1]; nextc=self.centroids[i+1]
                if target<center:
                    left_center=cumulative-(prev.weight-1)/2
                    frac=(target-left_center)/max(1e-12,center-left_center)
                    return prev.mean+max(0,min(1,frac))*(c.mean-prev.mean)
                right_center=cumulative+c.weight+(nextc.weight-1)/2
                frac=(target-center)/max(1e-12,right_center-center)
                return c.mean+max(0,min(1,frac))*(nextc.mean-c.mean)
            cumulative+=c.weight
        return self.centroids[-1].mean
    @property
    def memory_bytes(self): return len(self.centroids)*16

# L17: MinHash, LSH and SimHash
def shingles(text,k=3):
    words=_tokens(text)
    if not words:return set()
    if len(words)<k:return {" ".join(words)}
    return {" ".join(words[i:i+k]) for i in range(len(words)-k+1)}

def jaccard(a,b):
    a,b=set(a),set(b); u=a|b
    return len(a&b)/len(u) if u else 1.0

class MinHash:
    def __init__(self,num_perm=64):
        if num_perm<1:raise ValueError("num_perm must be positive")
        self.num_perm=num_perm
    def signature(self,items):
        values=list(items)
        if not values:return [2**64-1]*self.num_perm
        return [min(_hash64(v,s+500) for v in values) for s in range(self.num_perm)]
    @staticmethod
    def similarity(sig_a,sig_b):
        if len(sig_a)!=len(sig_b):raise ValueError("signature lengths must match")
        return sum(a==b for a,b in zip(sig_a,sig_b))/len(sig_a) if sig_a else 1.0

class LSH:
    def __init__(self,bands=16,rows=4):
        if bands<1 or rows<1:raise ValueError("bands and rows must be positive")
        self.bands,self.rows=bands,rows
    def candidates(self,signatures):
        buckets={}
        for key,sig in signatures.items():
            if len(sig)<self.bands*self.rows:raise ValueError("signature too short for bands × rows")
            for band in range(self.bands):
                chunk=tuple(sig[band*self.rows:(band+1)*self.rows])
                buckets.setdefault((band,chunk),[]).append(key)
        pairs=set()
        for members in buckets.values():
            for i,a in enumerate(members):
                for b in members[i+1:]:pairs.add(tuple(sorted((a,b))))
        return sorted(pairs)

def simhash(text,bits=64):
    weights=[0]*bits
    for token in _tokens(text):
        h=_hash64(token,900)
        for i in range(bits):weights[i]+=1 if (h>>i)&1 else -1
    return sum((1<<i) for i,w in enumerate(weights) if w>=0)
def hamming_distance(a,b):return (int(a)^int(b)).bit_count()

# L18: Heavy hitters
class MisraGries:
    def __init__(self,k=10):
        if k<2:raise ValueError("k must be >= 2")
        self.k=k; self.counters={}
    def update(self,item):
        if item in self.counters:self.counters[item]+=1
        elif len(self.counters)<self.k-1:self.counters[item]=1
        else:
            for key in list(self.counters):
                self.counters[key]-=1
                if self.counters[key]==0:del self.counters[key]
    def update_all(self,items):
        for x in items:self.update(x)
        return self.candidates()
    def candidates(self):return dict(self.counters)
    @property
    def memory_bytes(self):return len(self.counters)*32

class SpaceSaving:
    def __init__(self,k=10):
        if k<1:raise ValueError("k must be positive")
        self.k=k; self.counters={}
    def update(self,item):
        if item in self.counters:self.counters[item][0]+=1
        elif len(self.counters)<self.k:self.counters[item]=[1,0]
        else:
            victim=min(self.counters,key=lambda x:(self.counters[x][0],str(x)))
            minimum=self.counters[victim][0]; del self.counters[victim]
            self.counters[item]=[minimum+1,minimum]
    def update_all(self,items):
        for x in items:self.update(x)
        return self.candidates()
    def candidates(self):return {k:v[0] for k,v in self.counters.items()}
    def details(self):
        return {key: {"estimate": value[0], "error": value[1],
                      "lower_bound": value[0]-value[1]}
                for key,value in self.counters.items()}
    @property
    def memory_bytes(self): return len(self.counters)*40

def exact_frequencies(items):return dict(Counter(items))
