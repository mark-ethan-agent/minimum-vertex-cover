import os,sys
sys.setrecursionlimit(10000)

def solve(adj):
    # adj: list of neighbor bitmasks. Returns exact minimum vertex cover size.
    memo={}
    def deg(mask,v):
        return bin(adj[v]&mask).count('1')
    def matching_lb(mask):
        # greedy maximal matching size = lower bound
        used=0;c=0;m=mask
        while m:
            lsb=m&-m;v=lsb.bit_length()-1;m^=lsb
            nb=adj[v]&m
            if nb:
                u=(nb&-nb).bit_length()-1
                m&=~(1<<u);c+=1
        return c
    def greedy_ub(mask):
        c=0;m=mask
        while True:
            # strip isolated, take max-degree vertex
            best=-1;bd=0;mm=m
            while mm:
                lsb=mm&-mm;v=lsb.bit_length()-1;mm^=lsb
                d=bin(adj[v]&m).count('1')
                if d>bd:bd=d;best=v
            if bd==0:return c
            c+=1;m&=~(1<<best)
    def f(mask):
        # reductions
        add=0
        while True:
            # remove isolated vertices
            m=mask;iso=0
            while m:
                lsb=m&-m;v=lsb.bit_length()-1;m^=lsb
                if not adj[v]&mask:iso|=lsb
            if iso:
                mask&=~iso;continue
            if not mask:return add
            # degree-1: take its neighbor
            m=mask;acted=False
            while m:
                lsb=m&-m;v=lsb.bit_length()-1;m^=lsb
                nb=adj[v]&mask
                if nb and not nb&(nb-1):
                    u=nb.bit_length()-1
                    add+=1;mask&=~(1<<u);acted=True;break
            if acted:continue
            break
        if mask in memo:return add+memo[mask]
        lb=matching_lb(mask)
        ub=greedy_ub(mask)
        if lb>=ub:
            memo[mask]=ub;return add+ub
        # branch on max-degree vertex v: take v, or take all neighbors
        best_v=-1;bd=-1;m=mask
        while m:
            lsb=m&-m;v=lsb.bit_length()-1;m^=lsb
            d=bin(adj[v]&mask).count('1')
            if d>bd:bd=d;best_v=v
        v=best_v;nb=adj[v]&mask
        # order: cheaper-looking branch first
        r1=1+f(mask&~(1<<v))
        if r1<=lb:
            memo[mask]=r1;return add+r1
        r2=bd+f(mask&~nb&~(1<<v))
        r=r1 if r1<r2 else r2
        memo[mask]=r
        return add+r
    return f((1<<len(adj))-1)

def main():
    e=os.environ.get
    i=e('MAKEFUN_INPUT_DIR','/input');o=e('MAKEFUN_OUTPUT_DIR','/output')
    fn=os.listdir(i)[0]
    data=open(os.path.join(i,fn),'rb').read().split()
    it=iter(data)
    t=int(next(it)) if data else 0
    out=[]
    for _ in range(t):
        n=int(next(it));m=int(next(it))
        adj=[0]*n
        for _ in range(m):
            u=int(next(it));v=int(next(it))
            adj[u]|=1<<v;adj[v]|=1<<u
        out.append(str(solve_dense(adj)))
    os.makedirs(o,exist_ok=True)
    open(os.path.join(o,fn[:-2]+'out'),'w').write('\n'.join(out)+'\n')


def solve_dense(adj):
    # MVC = N - max independent set = N - max clique in complement (Tomita BBMC)
    n=len(adj);full=(1<<n)-1
    comp=[full&~adj[v]&~(1<<v) for v in range(n)]
    best=[0]
    def expand(size,P):
        # greedy coloring of complement graph on P
        order=[];bounds=[];uncolored=P;color=0
        while uncolored:
            color+=1;avail=uncolored
            while avail:
                lsb=avail&-avail;v=lsb.bit_length()-1
                order.append(v);bounds.append(color)
                uncolored&=~lsb;avail&=~lsb;avail&=~comp[v]
        for idx in range(len(order)-1,-1,-1):
            if size+bounds[idx]<=best[0]:return
            v=order[idx]
            newP=P&comp[v]
            if newP:expand(size+1,newP)
            elif size+1>best[0]:best[0]=size+1
            P&=~(1<<v)
    expand(0,full)
    return n-best[0]

if __name__=='__main__':
    main()
