from collections import defaultdict, Counter
import random
import re
import math
from sklearn.model_selection import train_test_split
import pandas as pd
from tokenizers import Tokenizer


class NGramModel:
    def __init__(self, n, temperature=1):
        self.model = defaultdict(Counter)
        self.n = n
        self.vocab = set()
        self.temperature = temperature


    def train(self, stories):
        for sentences in stories:
            encoded = tokenizer.encode(sentences)
            tokens = encoded.tokens
            tokens = ["<s>"] * (self.n - 1) + tokens + ["</s>"]
            for i in range(len(tokens) - self.n + 1):
                context = tuple(tokens[i:i+self.n-1])
                next_token = tokens[i+self.n-1]
                self.model[context][next_token] += 1
        for context in self.model:
            self.vocab.update(self.model[context].keys())

    def generate(self, max_tokens=100, smoothing=False):
        context = ["<s>"] * (self.n - 1)
        result = []
        for _ in range(max_tokens):
            next_candidates = self.model[tuple(context)]
            if smoothing:
                for word in self.vocab:
                    if word not in next_candidates.keys():
                        next_candidates[word] = 1
            if not next_candidates:
                break

            logits = [math.log(count + 1e-12) for count in next_candidates.values()]
            
            # Scale logits by temperature
            scaled_logits = [logit / (1e-12+self.temperature) for logit in logits]
            # Convert to probabilities using softmax
            max_logit = max(scaled_logits)
            exp_logits = [math.exp(logit - max_logit) for logit in scaled_logits]
            total_exp = sum(exp_logits)
            probs = [exp_logit / total_exp for exp_logit in exp_logits]
            # Sample next token
            next_token = random.choices(list(next_candidates.keys()), weights=probs)[0]

            result.append(next_token)
            context = (context + [next_token])[-(self.n - 1):]
            if next_token == "</s>":
                break
        return " ".join(result)
    
    def generate_backoff_interpolation(self, NGs, weights, max_tokens=100):
        if not self in NGs:
            NGs.append(self)
        context = ["<s>"] * (self.n - 1)
        full_context = context
        result = []
        cur_NG = self
        for _ in range(max_tokens):
            next_candidates = cur_NG.model[tuple(context)]
            
            if not next_candidates:
                break
            next_token = random.choices(list(next_candidates.keys()),
                                        weights=next_candidates.values())[0]

            result.append(next_token)

            gram = random.choices([i for i in range(1,len(NGs)+1)], weights=weights, k=1)[0]
            full_context = (full_context + [next_token]) 
            if gram == 1:
                context = []
            else: 
                context = full_context[-(gram - 1):]    
            cur_NG = NGs[gram-1]    
            cur_NG = NGs[gram-1]
            
            if next_token == "</s>":
                break
        return " ".join(result)
    
    
    def get_perplexity(self, sentence):
        encoded = tokenizer.encode(sentence)
        tokens = encoded.tokens
        tokens = ["<s>"] * (self.n - 1) + tokens + ["</s>"]
        p_sentence_log = 0
        count = 0
        for i in range(len(tokens) - self.n + 1):
            context = tuple(tokens[i:i+self.n-1])
            next_token = tokens[i+self.n-1]
            if not self.model[context]:
                return 1e10
            p = self.model[context][next_token]/sum(self.model[context].values())
            p_sentence_log += math.log(p+1e-12)
            count+=1
        return math.exp(-p_sentence_log / count)
    
    def get_perplexity_smoothing(self, sentence):
        encoded = tokenizer.encode(sentence)
        tokens = encoded.tokens
        tokens = ["<s>"] * (self.n - 1) + tokens + ["</s>"]
        
        p_sentence_log = 0
        count = 0
        for i in range(len(tokens) - self.n + 1):
            context = tuple(tokens[i:i+self.n-1])
            next_token = tokens[i+self.n-1]
            p = (1+self.model[context][next_token])/(sum(self.model[context].values())+len(self.vocab))
            p_sentence_log += math.log(p)
            count += 1
        return math.exp(-p_sentence_log / count)
    
    def get_perplexity_backoff_interpolation(self, sentence, NG1, NG2, NG3, w1, w2, w3, w4):
        def safe_prob(context, next_token):
            if not sum(context.values()):
                return 0
            return context[next_token]/sum(context.values())
        encoded = tokenizer.encode(sentence)
        tokens = encoded.tokens
        tokens = ["<s>"] * (self.n - 1) + tokens + ["</s>"]
        p_sentence_log = 0
        count = 0
        for i in range(len(tokens) - self.n + 1):
            context_4 = tuple(tokens[i:i+self.n-1])
            context_3 = tuple(tokens[i:i+2])
            context_2 = tuple(tokens[i:i+1])
            context_1 = tuple(tokens[i])
            next_token = tokens[i+self.n-1]
            p_4 = safe_prob(self.model[context_4], next_token)
            p_3 = safe_prob(NG3.model[context_3], next_token)
            p_2 = safe_prob(NG2.model[context_2], next_token)
            p_1 = safe_prob(NG1.model[context_1], next_token)
            if not (p_1 or p_2 or p_3 or p_4):
                continue
            p_sentence_log += math.log(w1*p_1 + w2*p_2 + w3*p_3 + w4*p_4)
            count += 1
        if count == 0:
            print("")
        return math.exp(-p_sentence_log / count)
    
def clean_text(text):
    text = str(text)
    text = re.sub(r"[ـ‏]", "", text)                
    text = text.replace("ي", "ی").replace("ك", "ک")   
    text = re.sub(r"\s+", " ", text).strip()           
    return text

df = pd.read_parquet("tinyStory.parquet")
df["clean_Persian"] = df["Persian"].apply(clean_text)

tokenizer = Tokenizer.from_file("tinyStories_fa_bpe.json")


train_df, val_df = train_test_split(df.iloc[:5000], test_size=0.2, random_state=42)
train_stories = list(train_df["clean_Persian"])
val_stories = list(val_df["clean_Persian"])

train_tokens = [tokenizer.encode(t).tokens for t in train_df["clean_Persian"]]
val_tokens   = [tokenizer.encode(t).tokens for t in val_df["clean_Persian"]]



model_1_gram = NGramModel(1)
model_2_gram = NGramModel(2)
model_3_gram = NGramModel(3)
model_4_gram = NGramModel(4)



model_1_gram.train(train_stories[:1000])
model_2_gram.train(train_stories[:1000])
model_3_gram.train(train_stories[:1000])
model_4_gram.train(train_stories[:1000])

# interpolation_sentence = model_4_gram.generate_backoff_interpolation([model_1_gram, model_2_gram, model_3_gram, model_4_gram], [0.1, 0.2, 0.3, 0.4], 100)
# smoothing_sentence = model_4_gram.generate(100, smoothing=True)

# smoothing
smoothing_perplexity_ls = []
for story in val_stories:
    smoothing_perplexity_ls.append(model_4_gram.get_perplexity_smoothing(story))
smoothing_perplexity = sum(smoothing_perplexity_ls)/len(smoothing_perplexity_ls)

# interpolation
interpolation_perplexity_ls = []
for story in val_stories:
    interpolation_perplexity_ls.append(model_4_gram.get_perplexity_backoff_interpolation(story, model_1_gram, model_2_gram, model_3_gram, 0.1, 0.2, 0.3, 0.4))
interpolation_perplexity = sum(interpolation_perplexity_ls)/len(interpolation_perplexity_ls)

# stupid backoff
p = 1
stupid_backoff_perplexity_ls = []
for story in val_stories:
    stupid_backoff_perplexity_ls.append(model_4_gram.get_perplexity_backoff_interpolation(story, model_1_gram, model_2_gram, model_3_gram, 0.4**3*p, 0.4**2*p, 0.4*p, p))
backoff_perplexity =sum(stupid_backoff_perplexity_ls)/len(stupid_backoff_perplexity_ls)


perplexity_ls = []
for story in val_stories:
    perplexity_ls.append(model_4_gram.get_perplexity(story))
perplexity =sum(perplexity_ls)/len(perplexity_ls)



# print(f"interpolation sentence: {interpolation_sentence}")
# print(f"smoothing sentence: {smoothing_sentence}")
print(f"smoothing perplexity: {smoothing_perplexity}")
print(f"interpolation perplexity: {interpolation_perplexity}")
print(f"backoff perplexity: {backoff_perplexity}")
print(f" perplexity: {perplexity}")