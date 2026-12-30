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

if __name__=='__main__':
    torch.manual_seed(0)
    allow_cuda=False
    device='cuda' if torch.cuda.is_available() and allow_cuda else 'cpu'
    model=LLama.build(
        checkpoints_dir='Llama-2-7b/',
        tokenizer_path='Llama-2-7b/tokenizer.model/',
        load_model=True,
        max_batch_size=3,
        max_seq_len=1024,
        device=device
    )
    print("ALL OK") 
