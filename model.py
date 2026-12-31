import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelArgs:
    dim:int = 4096
    n_layers:int=32
    n_heads:int=32 # Number of heads for query
    n_kv_heads: Optional[int]=None # Number of heads for K and V
    vocab_size=-1 # This will be set when we load the tokenizer
    multiple_of:int=256
    ffn_multiple_of:Optional[float]=None
# These 2 dim indicate the hidden dim of the ffn layer the basic idea is when we use grouped query
# attention we reduce n_heads of K and V(Main idea of GQA) for less memory access 
# but to keep the parameters the same
    norm_eps:float=1e-5

    # Needed for KV cachw
    max_batch_size:int=32
    max_seq_len:int=2048

    device:str=None

# Here we compute all the theeta values and m corresponding to all possible positiosn
def precompute_theta_pos_frequencies(head_dim:int,seq_len:int,device:str,theeta:float=10000.0): #10000 comes from LLama 2 paper
    # seq_len is all the possible positions
    #As written in paper the head_dim must be even 
    assert head_dim%2==0,"Head_dim must be divisible by zero"

    #Build the theeta parameter according to the formula theeta_i=10000**(-2(i-1)/d)   shape :(head_dim/2)
    theeta_numinator=torch.arange(0,head_dim,2).float()
    theeta=1.0/(theeta**theeta_numinator/head_dim).to(device) #Shape: (head_dim/2)

    #Construct the postions (the 'm' parameter)
    m=torch.arange(seq_len,device=device)

    #Multiply each theeta by each position using the outer product m(seq_len) *(outer) theeta(head_dim/2)--->freq(seq_len,head_dim/2)
    # so outer product multiplies each pos of 1st vec to all 2nd vec postions and stores them as one vec
    freqs=torch.outer(m,theeta_numinator).float() 
    
    #(seq_len,head_dim/2)--->(seq_len,head_dim/2)
    # We compute the complex numbers in the polar form c=R*exp(i*m*theeta)=cos(m0)+i*sin(m0) Where R=1 as Follows:
    freqs_complex=torch.polar(torch.ones_like(freqs),freqs)
    return freqs_complex

def apply_RoPE(x:torch.Tensor,freq_complex:torch.Tensor,device:str):

    #(B,seq_len,h,head_dim)--->(B,seq_len,h,head_dim/2)
    x_complex=torch.view_as_complex(x.float().reshape(*x.shape[:-1],-1,2))

    # (seq_len,head_dim/2)--->(1,1,seq_len,head_dim/2)
    freq_complex=freq_complex.unsqueeze(0).unsqueeze(2)

    x_rotated=x_complex*freq_complex #-->(B,seq_len,h,head_dim/2)

    # (B,seq_len,h,head_dim/2)-->(B,seq_len,h,head_dim/2,2)
    x_out=torch.view_as_real(x_rotated)

    # (B,seq_len,h,head_dim/2,2)-->(B,seq_len,h,head_dim)
    x_out=x_out.reshape(*x.shape)

    return x_out.type_as(x).to(device)

class RMSnorm(nn.Module):
    def __init__(self, dim:int,eps:int=1e-6):
        super().__init__()
        self.eps=eps
        self.dim=dim
        self.gamma=nn.Parameter(torch.ones(self.dim))

    def forward(self,a:torch.Tensor):
    # norm=(B,seq_len,dim)*(B,seq_len,1)        
        norm=a*torch.rsqrt(a.float().pow(2).mean(-1,keepdim=True)+self.eps)
        return self.gamma *norm.type_as(a)

def repeat(x:torch.tensor,n_rep:int):
    batch_size,seq_len,n_kv_heads,head_dim=x.shape
    if n_rep==1:
        return x
    else:
        return (
            #(B,seq_len,n_kv_heads,head_dim)
            x[:,:,:,None,:head_dim]
            .expand(batch_size,seq_len,n_kv_heads,n_rep,head_dim)
            .reshape(batch_size,seq_len,n_kv_heads*n_rep,head_dim)
        )

class Selfattention(nn.Module):
    def __init__(self, args:ModelArgs):
        super().__init__()
        self.n_kv_heads=args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        self.n_heads_q=args.n_heads

        # Indicates how many times heads of the keys and values should be repeated to match heads of queries
        self.n_rep=self.n_heads_q//self.n_kv_heads

        # part of the dim that every head will get when it is splitted 
        self.head_dim=args.dim//args.n_heads

        self.w_q=nn.Linear(args.dim,args.n_heads*self.head_dim,bias=False)
        self.w_k=nn.Linear(args.dim,self.n_kv_heads*self.head_dim,bias=False)
        self.w_v=nn.Linear(args.dim,self.n_kv_heads*self.head_dim,bias=False)
        self.w_o=nn.Linear(self.head_dim*args.n_heads,args.dim ,bias=False)

        self.cache_k=torch.zeros((args.max_batch_size,args.max_seq_len,self.n_kv_heads,self.head_dim))
        self.cache_v=torch.zeros((args.max_batch_size,args.max_seq_len,self.n_kv_heads,self.head_dim))

    def forward(self,x:torch.Tensor,start_pos:int,freqs_complex:torch.Tensor):
        batch_size,seq_len,_=x.shape #(B,1,dim)

        xq=self.w_q(x) #(B,1,dim)--->(B,1,n_heads*head_dim:args.dim)
        xv=self.w_v(x) #(B,1,dim)--->(B,1,n_kv_heads*head_dim)
        xk=self.w_k(x) #(B,1,dim)--->(B,1,n_kv_heads*head_dim)

        # (B,1,n_heads,head_dim)
        xq=xq.reshape(batch_size,seq_len,self.n_heads_q,self.head_dim)
        # (B,1,n_kv_heads,head_dim)
        xv=xv.reshape(batch_size,seq_len,self.n_kv_heads,self.head_dim)
        xk=xk.reshape(batch_size,seq_len,self.n_kv_heads,self.head_dim)

        #Apply RoPE
        xq=apply_RoPE(xq,freqs_complex,x.device)
        xk=apply_RoPE(xk,freqs_complex,x.device)

        if seq_len==1: # When we inference one token at a time
            # Replace the entry in th cache for this token
            #:batch_size is used if we have one token for may batches we replace the entry start pos
            # particularly for every batch
            self.cache_k[:batch_size,start_pos:start_pos+seq_len]=xk
            self.cache_v[:batch_size,start_pos:start_pos+seq_len]=xv
        
            #Retrieve all the cached keys and values so far
            # (B,seq_len_kv,H_KV,head_dim) seq_len_kv=start_pos because k and v contains all prev values
            keys=self.cache_k[:batch_size,:start_pos+seq_len]
            values=self.cache_v[:batch_size,:start_pos+seq_len]
        else:
            keys=xk
            values=xv
        # Repeat thr num of heads of K and V to reach the number of heads of queries
            keys=repeat(keys,self.n_rep)
            values=repeat(values,self.n_rep)

        xq=xq.transpose(1,2)
        keys=keys.transpose(1,2)
        values=values.transpose(1,2)

        scores=(xq@keys.transpose(-1,-2))*self.head_dim**-0.5
        if seq_len!=1: # We inference one token at a time
            mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        scores=F.softmax(scores.float(),dim=-1).type_as(x)
        scores=scores@values
        scores=scores.transpose(1,2).contiguous().view(batch_size,seq_len,-1)
        return self.w_o(scores)

class feedforwardnet(nn.Module):
    def __init__(self, args:ModelArgs):
        super().__init__()
        hidden_dim=args.dim*4
        hidden_dim=int(2*hidden_dim/3)
        if args.ffn_multiple_of is not None:
            hidden_dim=int(hidden_dim*args.ffn_multiple_of)

        #Round the hidden_dim to the nearest multiple of the multiple_of parameter
        hidden_dim=args.multiple_of*((hidden_dim+args.multiple_of-1)//args.multiple_of)

        self.w1=nn.Linear(args.dim,hidden_dim,bias=False)
        self.v1=nn.Linear(args.dim,hidden_dim,bias=False)
        self.w2=nn.Linear(hidden_dim,args.dim)

    def forward(self,x:torch.tensor):
        return self.w2((F.silu(self.w1(x))*self.v1(x)))
    
class EncoderBlock(nn.Module):
    def __init__(self, args:ModelArgs):
        super().__init__()
        self.dim=args.dim
        self.n_heads=args.n_heads
        self.head_dim=args.dim//args.n_heads

        self.attention=Selfattention(args)
        self.feedforward=feedforwardnet(args)

        #RMS before attention
        self.attention_norm=RMSnorm(dim=args.dim,eps=args.norm_eps)
        #RMS before feedforward
        self.feedforward_norm=RMSnorm(dim=args.dim,eps=args.norm_eps)

    def forward(self,x:torch.Tensor,start_pos:int,freq_complex:torch.Tensor): #Start_pos =pos of token
        h=x+self.attention(self.attention_norm(x),start_pos,freq_complex)
        out=h+self.feedforward(self.feedforward_norm(h))
        return out

class Transformer(nn.Module):
    def __init__(self, args:ModelArgs):
        super().__init__()

        assert args.vocab_size!=-1,"Vocab_size must be set"
        self.vocab_size=args.vocab_size
        self.dim=args.dim
        self.args=args
        self.n_layers=args.n_layers
        self.tok_embedding=nn.Embedding(self.vocab_size,self.dim)
        self.layers=nn.ModuleList(*[EncoderBlock(args) for i in range(args.n_layers)])
        self.norm=RMSnorm(self.dim,eps=args.norm_eps)
        self.output=nn.Linear(self.dim,self.vocab_size,bias=False)

        # Pre-computing frequencies of RPE
        self.freqs_complex= precompute_theta_pos_frequencies(
            self.args.dim//self.args.n_heads,self.args.max_seq_len*2,device=self.args.device)
        
    def forward(self,tokens:torch.tensor,start_pos:int):
        batch_size,seq_len=tokens.shape # (B,seq_len)

        assert seq_len==1,"Only one token at a time can be processed"
        h=self.tok_embedding(tokens) # (B,seq_len)--->(B,seq_len,dim)

        # Retreive the  pairs (m,theeta) corresponding to positions (start_pos,start_pos*seq_len)
        freqs_complex=self.freqs_complex(start_pos,start_pos*seq_len)
        for layer in self.layers:
            h=layer(h,start_pos,freqs_complex)
        h=self.norm(h)
        output=self.output(h).float()
        return output