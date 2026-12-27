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