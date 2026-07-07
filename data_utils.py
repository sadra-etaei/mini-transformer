from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

def build_tokenizer(dataset, lang,vocab_size):
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"], vocab_size=vocab_size)
    
    def batch_iterator():
        for item in dataset:
            yield item["translation"][lang]
            
    tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)
    return tokenizer
