from typing import Optional
import torch
import time
from pathlib import Path
from sentencepiece import SentencePieceProcessor
import json 
import tqdm

from model import ModelArgs,Transformer

class LLama:
    def __init__(self,model:Transformer,tokenizer:SentencePieceProcessor,args:ModelArgs):
        self.model=model
        self.tokenizer=tokenizer
        self.model_args=args

    @staticmethod
    def build(checkpoints_dir:str,tokenizer_path: str, load_model: bool, max_seq_len:int,max_batch_size:int,device:str):
        #Fetch the checkpoints_dir list and load them on the cpu or memory.
        prev_time=time.time()
        if load_model: #checks whether to load pretrained weight 
            check_points=sorted(Path(checkpoints_dir).glob('*.pth')) #Model Checkpoints list
            assert len(check_points)>0,'No Checkpoints files found'
            chk_path=check_points[0] #pick the first ones
            print(f"Loading Checkpoints {chk_path}")
            check_point=torch.load(chk_path,map_location='cpu') #Actual Loading of Model
            print(f'Loaded Checkpoint in {(time.time() - prev_time):.2f}') #Time taken to load the model
            prev_time=time.time()

        # Load the params of LLama 2
        with open(Path(checkpoints_dir) / 'params.json','r') as f: #Reading the params of the model from json
            params=json.loads(f.read())

        #Create modelargs class by params
        modelargs:ModelArgs=ModelArgs(
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            device=device,
            **params
        )

        #Load the tokenzier and initialze vocab size in args
        tokenizer=SentencePieceProcessor()
        tokenizer.load(tokenizer_path)
        modelargs.vocab_size=tokenizer.vocab_size()

        if device=='cuda':
            torch.set_default_tensor_type(torch.float16)
        else:
            torch.set_default_tensor_type(torch.bfloat16)

        # Create the model
        model=Transformer(modelargs).to(device)

        # Load Model States from the memory into our model.
        # When we load a checkpoint, it is list of keys and values each key and values is the matrix in model like weights of some layers
        if load_model:
            del check_point['rope.freqs'] # we computed the freq ourselves
            #Strict will throw an error if our names of parameters does not match the original LLama 2 params
            model.load_state_dict(check_point,strict=True)
            print(f"Loaded State dict in  {(time.time()-prev_time):.2f}")

        return LLama(model,tokenizer,modelargs)

    #Inference the Model
    def text_completion(self,prompts:list[str],temperature:float=0.6,top_p:float=0.9,max_gen_len:Optional[int]=None):

        #if max_gen_len is not given
        if max_gen_len is None:
            max_gen_len=self.model_args.max_seq_len*1

        #Convert each prompt into token
        prompts_tokens=[self.tokenizer.encode(prompt,out_type=int,add_bos=True,add_eos=False) for prompt in prompts]

        
        batch_size=len(prompts_tokens)
        assert batch_size <= self.model_args.max_batch_size, f"batch size must be less than or equal to {self.model_args.max_batch_size}"

        max_prompt_len = max([len(prompt) for prompt in prompts_tokens])
        # Make sure that the prompt len is not larger than the max seq_len  
        assert max_prompt_len <=self.model_args.max_seq_len, f"prompt length must be less than or equal to {self.model_args.max_seq_len}"

        total_len = min(self.model_args.max_seq_len, max_gen_len + max_prompt_len)

        #Create the list that will contain  the genenrated token, along with the initial prompt tokens
        pad_id=self.tokenizer.pad_id()
        tokens=torch.full((batch_size,total_len),pad_id,dtype=torch.long,device=device) # Each item is padding token
        # Fill Initial Tokens with prompt tokens
        for k,t in enumerate(prompts_tokens):
            # Populate the Initial Tokens with prompt tokens
            tokens[k,:len(t)]=torch.tensor(t,dtype=torch.long)

        # Variable that tells whether we reached eos or not
        eos_reached=torch.Tensor([False]*batch_size,device=device)

        prompt_token_mask=tokens!=pad_id # True if token is prompt False if its pad   

        for cur_pos in tqdm(range(1,total_len),desc='Generating tokens'):
            with torch.no_grad():
                logits=self.model(tokens[:,cur_pos-1:cur_pos],cur_pos)
            if temperature>0:
                probs=torch.nn.functional.softmax(logits[:,-1]/temperature,dim=-1)
                next_token=self._sample_top_p(probs,top_p)
            else:
                next_token=torch.argmax(logits[:,-1],dim=-1)

            next_token=next_token.reshape(-1)

            #Only replace the token if it is padding token bcz we only care about
            next_token=torch.where(prompt_token_mask[:,cur_pos],tokens[:,cur_pos],next_token,)
            tokens[:,cur_pos]=next_token

            #EOS is reached only if we found a EOS token for a padding position
            eos_reached |= (~prompt_token_mask[:,cur_pos]) & (next_token==self.tokenizer.eos_id())
            if all(eos_reached):
                break

        out_tokens=[]
        out_text=[]

        for prompt_index,cur_prompt_tokens in enumerate(tokens.tolist()):

            #Cut to the EOS token , if present
            if self.tokenizer.eos_id() in cur_prompt_tokens:  
                eos_idx=cur_prompt_tokens.index(self.tokenizer.eos_id())
                cur_prompt_tokens=cur_prompt_tokens[:eos_idx]

            out_tokens.append(cur_prompt_tokens)
            out_text.append(self.tokenizer.decode(cur_prompt_tokens))

        return (out_tokens,out_text)

    def _sample_top_p(prob:torch.Tensor,p:float):
        probs_sort,prob_idx=torch.sort(prob,dim=-1,descending=True)
        prob_sum=torch.cumsum(probs_sort,dim=-1)
        mask=prob_sum-probs_sort>p # First Shif and then mask
        probs_sort[mask]=0.0
        #Redistributing the probs
        probs_sort.div_(probs_sort.sum(dim=-1,keepdim=True))

        next_token=torch.multinomial(probs_sort,num_samples=1)
        # Because we sorted the prob our vocab order is gone and we get it back through the below mwthod 
        next_token= torch.gather(prob_idx,-1,next_token)
        return next_token


if __name__=='__main__':
    torch.manual_seed(0)
    allow_cuda=False
    device='cuda' if torch.cuda.is_available() and allow_cuda else 'cpu'

    prompts = [
        "Simply put, the theory of relativity states that ",
        "If Google was an Italian company founded in Milan, it would",
        # Few shot promt
        """Translate English to French:
        
        sea otter => loutre de mer
        peppermint => menthe poivrée
        plush girafe => girafe peluche
        cheese =>""",
        # Zero shot prompt
        """Tell me if the following person is actually Doraemon disguised as human:
        Name: Umar Jamil
        Decision: 
        """
    ]
    model=LLama.build(
        checkpoints_dir='Llama-2-7b/',
        tokenizer_path='Llama-2-7b/tokenizer.model/',
        load_model=True,
        max_batch_size=len(prompts),
        max_seq_len=1024,
        device=device
    )
    print("ALL OK") 

    # Inference the model
    out_tokens,out_text=model.text_completion(prompts,max_gen_len=64)
    assert len(out_text)==len(prompts)
    for i in range(len(out_text)):
        print(f'{out_text[i]}')
        print("*"*50)