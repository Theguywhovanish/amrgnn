"""Use unchanged Pyseer parsing/fitting with disk-backed sparse-array construction."""
import array
import io
import os
import tempfile
import shutil
import numpy as np
from scipy.sparse import csr_matrix
import pyseer.enet as enet
import pyseer.__main__ as cli

original=enet.load_all_vars
temporary_directories=[]

class DiskCSR(csr_matrix):
    def __getitem__(self,key):
        if isinstance(key,tuple) and isinstance(key[0],np.ndarray) and isinstance(key[1],slice) and key[1]==slice(None):
            rows=key[0]
            directory=tempfile.mkdtemp(prefix='pyseer_filtered_',dir=os.environ.get('PYSEER_SPARSE_TMP','/tmp'))
            temporary_directories.append(directory)
            lengths=self.indptr[rows+1]-self.indptr[rows]
            pointers=np.concatenate(([0],np.cumsum(lengths))).astype(np.int32)
            count=int(pointers[-1])
            indices=np.memmap(os.path.join(directory,'indices.bin'),dtype=np.int32,mode='w+',shape=(count,))
            data=np.memmap(os.path.join(directory,'data.bin'),dtype=np.float64,mode='w+',shape=(count,))
            for j,row in enumerate(rows):
                lo,hi=self.indptr[row:row+2];a,b=pointers[j:j+2]
                indices[a:b]=self.indices[lo:hi];data[a:b]=self.data[lo:hi]
            indices.flush();data.flush()
            print('DISK-BACKED FILTERED MATRIX READY',len(rows),file=__import__('sys').stderr,flush=True)
            return csr_matrix((data,indices,pointers),shape=(len(rows),self.shape[1]),copy=False)
        return super().__getitem__(key)

def compact(var_type,p,burden,burden_regions,infile,all_strains,sample_order,min_af,max_af,max_missing,uncompressed):
    args=(var_type,p,burden,burden_regions)
    tail=(all_strains,sample_order,min_af,max_af,max_missing,uncompressed)
    # Compare real input's first 128 variants, including Rtab header already consumed by caller.
    position=infile.tell();sample=''.join(infile.readline() for _ in range(128));infile.seek(position)
    if sample:
        expected,expected_ids,expected_n=original(*args,io.StringIO(sample),*tail)
        observed,observed_ids,observed_n=build(*args,io.StringIO(sample),*tail)
        assert expected_ids==observed_ids and expected_n==observed_n
        assert expected.shape==observed.shape and (expected!=observed).nnz==0
        print('COMPACT LOADER PARITY PASSED: 128 real variants',file=__import__('sys').stderr,flush=True)
    return build(*args,infile,*tail)

def build(var_type,p,burden,burden_regions,infile,all_strains,sample_order,min_af,max_af,max_missing,uncompressed):
    directory=tempfile.mkdtemp(prefix='pyseer_sparse_',dir=os.environ.get('PYSEER_SPARSE_TMP','/tmp'))
    temporary_directories.append(directory)
    path=os.path.join(directory,'indices.bin');ptr=array.array('q',[0]);chosen=[];count=0;nnz=0
    cap=int(os.environ.get('PYSEER_MAX_VARIANTS','0'))
    start=infile.tell()
    if cap:
        eligible=0
        while True:
            eof,k,name,ks,nks,af,missing=enet.read_variant(infile,p,var_type,burden,burden_regions,uncompressed,all_strains,sample_order)
            if eof: break
            if k is not None and af>min_af and af<max_af and missing<max_missing: eligible += 1
        infile.seek(start)
        keep=set(np.linspace(0,max(eligible-1,0),min(cap,eligible),dtype=np.int64).tolist())
    else:
        eligible=None; keep=None
    with open(path,'wb') as target:
        eligible_seen=0
        while True:
            eof,k,name,ks,nks,af,missing=enet.read_variant(infile,p,var_type,burden,burden_regions,uncompressed,all_strains,sample_order)
            if eof:break
            if k is not None and af>min_af and af<max_af and missing<max_missing:
                if keep is None or eligible_seen in keep:
                    present=0 if af>.5 else 1
                    entries=np.flatnonzero(np.asarray(k)==present).astype(np.int32)
                    target.write(entries.tobytes());nnz+=len(entries);ptr.append(nnz);chosen.append(count)
                eligible_seen += 1
            count+=1
            if count%50000==0:print('COMPACT LOADED',count,'variants; nnz',nnz,file=__import__('sys').stderr,flush=True)
    if not chosen:raise ValueError('No variants passed filters')
    # The elastic-net implementation can exceed Docker's memory limit when
    # hundreds of thousands of unitigs pass the AF filter.  Keep a deterministic
    # evenly spaced subset of eligible variants; this is label-free and still
    # performed entirely on the training partition.
    if cap: print('VARIANT CAP APPLIED DURING LOAD',len(chosen),file=__import__('sys').stderr,flush=True)
    indices=np.memmap(path,dtype=np.int32,mode='r',shape=(nnz,))
    data=np.memmap(os.path.join(directory,'data.bin'),dtype=np.float64,mode='w+',shape=(nnz,));data[:]=1;data.flush()
    # int32 is sufficient for this cohort and nnz; avoid SciPy's index conversion copy.
    assert nnz<2**31
    indptr=np.asarray(ptr,dtype=np.int32)
    matrix=DiskCSR((data,indices,indptr),shape=(len(chosen),len(all_strains)),copy=False)
    return matrix,chosen,count

cli.load_all_vars=compact
# Pyseer's stock correlation filter reads one sparse row at a time.
# Keep its arithmetic and strict quantile comparison to preserve tie behavior.
if __name__=='__main__':
    try:cli.main()
    finally:
        for directory in temporary_directories:
            shutil.rmtree(directory)
