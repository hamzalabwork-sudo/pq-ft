"""Check of the transport construction in Lemma G4(b) of the supplement (sec:games).

Given an RFC 9162 inclusion proof of entry i in a tree of size s and a consistency proof from s to
s2, `transport` builds an inclusion proof of the same entry in the tree of size s2 using only those
two proofs. The script checks, for every 1 <= s < s2 <= 48 and every i < s on honest trees, that
both input proofs verify and that the constructed proof equals the RFC 9162 audit path and verifies.

    python formal/merkle_transport_check.py
"""
import hashlib
def H(b): return hashlib.sha256(b).digest()
def leaf(x): return H(b'\x00'+x)
def node(l,r): return H(b'\x01'+l+r)
def mth(D):
    n=len(D)
    if n==1: return leaf(D[0])
    k=1
    while k*2<n: k*=2
    return node(mth(D[:k]),mth(D[k:]))
def path(m,D):
    n=len(D)
    if n==1: return []
    k=1
    while k*2<n: k*=2
    if m<k: return path(m,D[:k])+[mth(D[k:])]
    return path(m-k,D[k:])+[mth(D[:k])]
def subproof(m,D,b):
    n=len(D)
    if m==n: return [] if b else [mth(D)]
    k=1
    while k*2<n: k*=2
    if m<=k: return subproof(m,D[:k],b)+[mth(D[k:])]
    return subproof(m-k,D[k:],False)+[mth(D[:k])]
def vinc(x,i,s,p,root):
    fn,sn,r=i,s-1,leaf(x)
    for c in p:
        if sn==0: return False
        if fn&1 or fn==sn:
            r=node(c,r)
            if not fn&1:
                while not (fn&1 or fn==0): fn>>=1; sn>>=1
        else: r=node(r,c)
        fn>>=1; sn>>=1
    return sn==0 and r==root
def vcons(s1,s2,fh,sh,p,trace=None):
    if s1==s2: return p==[] and fh==sh
    p=list(p)
    if s1&(s1-1)==0: p=[fh]+p
    fn,sn=s1-1,s2-1
    while fn&1: fn>>=1; sn>>=1
    fr=sr=p[0]
    for c in p[1:]:
        if sn==0: return False
        if fn&1 or fn==sn:
            if trace is not None: trace.append(('L',c,sr))
            fr=node(c,fr); sr=node(c,sr)
            if not fn&1:
                while not (fn&1 or fn==0): fn>>=1; sn>>=1
        else:
            if trace is not None: trace.append(('R',c,sr))
            sr=node(sr,c)
        fn>>=1; sn>>=1
    return fr==fh and sr==sh and sn==0
def frontier(s):
    out=[];a=0
    for b in range(s.bit_length()-1,-1,-1):
        if s>>b&1: out.append((a,b)); a+=1<<b
    return out
def transport(i,s,p,s2,pi,fh,sh):
    tr=[]
    assert vcons(s,s2,fh,sh,pi,tr)
    F=frontier(s); m=len(F)
    j=[jj for jj,(a,b) in enumerate(F) if a<=i<a+(1<<b)][0]
    t=F[j][1]
    if j==m-1:
        return p[:t]+[c for (_,c,_) in tr]
    lefts=[idx for idx,(k,_,_) in enumerate(tr) if k=='L']
    idx=lefts[m-2-j]
    return p[:t]+[tr[idx][2]]+[c for (_,c,_) in tr[idx+1:]]
N=48;D=[bytes([v]) for v in range(N)];cnt=0
for s in range(1,N+1):
  for s2 in range(s+1,N+1):
    pi=subproof(s,D[:s2],True); fh=mth(D[:s]); sh=mth(D[:s2])
    for i in range(s):
      p=path(i,D[:s]); assert vinc(D[i],i,s,p,fh)
      q=transport(i,s,p,s2,pi,fh,sh)
      assert q==path(i,D[:s2]),(s,s2,i); assert vinc(D[i],i,s2,q,sh); cnt+=1
print('ok',cnt)
