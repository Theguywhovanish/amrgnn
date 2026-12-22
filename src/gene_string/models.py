"""PyTorch gene pooling and adapter to the repository's real genomic encoder."""
import torch
from torch import nn

class SharedGeneGNN(nn.Module):
    """Input [B,G,1]; shared weighted edges, canonical node order, mean pooling."""
    def __init__(self, n_genes, edge_index, edge_weight, hidden=64, dropout=0.5):
        super().__init__()
        if n_genes<=0:
            raise ValueError("Cannot train on an empty gene graph")
        self.n_genes=n_genes
        self.register_buffer("edge_index",edge_index.long())
        self.register_buffer("edge_weight",edge_weight.float())
        self.identity=nn.Parameter(torch.empty(n_genes,hidden))
        nn.init.normal_(self.identity,std=0.02)
        self.input=nn.Linear(1,hidden)
        self.layers=nn.ModuleList([nn.Linear(hidden,hidden),nn.Linear(hidden,hidden)])
        self.norms=nn.ModuleList([nn.LayerNorm(hidden),nn.LayerNorm(hidden)])
        self.dropout=nn.Dropout(dropout)

    def forward(self,presence):
        if presence.ndim!=3 or presence.shape[1:]!=(self.n_genes,1):
            raise ValueError("Expected [batch,n_genes,1]")
        if not torch.isfinite(presence).all():
            raise ValueError("Missing/error gene features cannot be treated as zero")
        h=self.input(presence)+presence*self.identity[None,:,:]
        source,target=self.edge_index
        degree=h.new_ones(self.n_genes)
        degree.index_add_(0,target,self.edge_weight)
        norm=self.edge_weight*(degree[source]*degree[target]).rsqrt()
        for layer,ln in zip(self.layers,self.norms):
            # Symmetric normalized adjacency with an explicit unit self-message.
            agg=h/degree[None,:,None]
            agg=agg.index_add(1,target,h[:,source,:]*norm[None,:,None])
            h=self.dropout(torch.relu(ln(layer(agg))))
        return h.mean(dim=1)

class ExistingGenomicEncoder(nn.Module):
    """Use existing GNNModel layers; expose embeddings before the prediction head."""
    def __init__(self,cfg,c_in):
        super().__init__()
        from models import GNNModel
        model=GNNModel(cfg,c_in)
        self.layers_1=model.layers_1
        self.layers_2=model.layers_2
        self.output_dim=2*cfg.gnn.c_hidden

    def forward(self,x,edge_1,edge_2):
        from torch_geometric.nn import MessagePassing
        outputs=[]
        for layers,edges in [(self.layers_1,edge_1),(self.layers_2,edge_2)]:
            h=x
            for layer in layers:
                h=layer(h,edges) if isinstance(layer,MessagePassing) else layer(h)
            outputs.append(h)
        return torch.cat(outputs,dim=-1)

class PredictionHead(nn.Module):
    def __init__(self,dim,outputs,hidden=64,dropout=0.5):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(dim,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,outputs))
    def forward(self,x):
        return self.network(x)

class CombinedModel(nn.Module):
    def __init__(self,mode,outputs,gene=None,genomic=None,hidden=64,dropout=0.5):
        super().__init__()
        self.mode,self.gene,self.genomic=mode,gene,genomic
        width=(hidden if gene is not None else 0)+(genomic.output_dim if genomic is not None else 0)
        self.head=PredictionHead(width,outputs,hidden,dropout)

    def forward(self,indices,presence=None,genomic_x=None,edges=None):
        values=[]
        if self.genomic is not None:
            values.append(self.genomic(genomic_x,*edges)[indices])
        if self.gene is not None:
            values.append(self.gene(presence[indices,:,None]))
        return self.head(torch.cat(values,dim=-1))

def interval_loss(pred,bounds,codes,mask):
    """codes: =0, < or <= -1, > or >= +1. Missing cells do not enter loss."""
    if not mask.any():
        raise ValueError("No observed labels in loss batch")
    delta=pred-bounds
    residual=torch.where(codes<0,delta.clamp_min(0),
                torch.where(codes>0,delta.clamp_max(0),delta))
    return residual[mask].square().mean()
