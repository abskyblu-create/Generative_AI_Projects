import torch
import re

#-----------------
def tokenize_text_spacy(text):#Pretrained NLP Tokenizer using spacy library
	import spacy
	nlp = spacy.load("en_core_web_sm")
	doc = nlp(text)
	return [token.text for token in doc]
	
def tokenize_text_spacy_Option_1(text, chunk_size=1000000):
	# spaCy has a default text length limit of 1,000,000 characters (nlp.max_length = 1_000_000).
	# This is to prevent out-of-memory errors when we feed an entire book or dataset into nlp(text) at once.
	# We can get an error like: ValueError: [E088] Text of length 1346804 exceeds maximum of 1000000. if we used tokenize_text_gpt(text) with a text of length 1346804
    import spacy
    nlp = spacy.load("en_core_web_sm")
    nlp.max_length = chunk_size + 1000
    tokens = []
    
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i+chunk_size]
        doc = nlp(chunk)
        tokens.extend([token.text for token in doc])
    
    return tokens

def tokenize_text_spacy_Option_3(text, chunk_size=1_000_000, model="en_core_web_sm"):
    """
    Just tokenize_text_spacy_Option_3 with tqdm to watch progress
    Tokenizes a long text using spaCy, handling texts longer than spaCy's max_length
    and showing a progress bar with tqdm.

    Args:
        text (str): Text to tokenize.
        chunk_size (int, optional): Size of text chunks. Defaults to 1,000,000.
        model (str, optional): spaCy language model to use. Defaults to "en_core_web_sm".

    Returns:
        list: List of token strings.
    """
    from tqdm import tqdm
    import spacy
    nlp = spacy.load(model)
    nlp.max_length = chunk_size + 1000  # Slightly above chunk_size to prevent errors

    tokens = []
    for i in tqdm(range(0, len(text), chunk_size), desc="Tokenizing text"):
        chunk = text[i:i + chunk_size]
        doc = nlp(chunk)
        tokens.extend([token.text for token in doc])

    return tokens


def tokenize_text_spacy_Option_2(text, chunk_size=1000000):
	# Can safely set this to len(text) + 1000 but not practical for huge dataset, it will work for this project since our dataset is really small compared to real training data
	import spacy
	def tokenize_text_spacy(text):
		nlp = spacy.load("en_core_web_sm")
		#nlp.max_length = 2_000_000  # or higher if needed
		nlp.max_length = len(text) + 1000
		doc = nlp(text)
		return [token.text for token in doc]

	
 
def tokenize_text_gpt(text):
	# Use subword tokenizers like Byte-Pair Encoding(BPE) wordPiece or SentencePiece standard for LLMs
	from transformers import AutoTokenizer
	tokenizer = AutoTokenizer.from_pretrained("gpt2")

	tokens = tokenizer.tokenize(text)
	return tokens

def tokenize_text(text):
    """
    Function to transform the text into a list of words when training the model at the word level
    Separate text by words, punctuation and whitespace, but it's not a linguistic tokenizer it's more of a string splitter that captures everything including spaces and line breaks as individual tokens. It doesn’t create linguistic tokens (like "don’t" → "do" + "n’t"). It splits text wherever it sees punctuation, whitespace or a boundary between word and non-word characters.
    
    Uses a regular expression to tokenize the text into words while preserving spaces and line breaks.
    """
    tokens =  re.findall(r'\w+|[\.,;!?"]+|\n|\t|.', text)
    return tokens
#-----------------
def mapp(text): # return 2 dictionnaries mapping each token to an integers and vice versa
  list_token = sorted(list(set(text)))
  vocab_size = len(list_token)
  stoi = {c:i for i,c in enumerate(list_token)}
  itos = {i:c for i,c in enumerate(list_token)}

  return vocab_size, stoi, itos
#-----------------

def splitting_data(frac, data): #split the data in validation_set and training_set
    z = int(frac*len(data))
    train_set = data[:z]
    validation_set = data[z:]
    return train_set, validation_set
  
#-----------------

def encode(text, stoi): #encode a list of token into a list of integers 
  list_integers = []
  for c in text:
    list_integers.append(stoi.get(c, 2)) # if the word is not in the dictionary it encode it as a space
    # ask the student to modify this by adding an OOV (Out Of VOcabulary) tokens to stoi and itos dictionary.
    # By analyzing the morphological structure of OOV words, LLMs can leverage their knowledge of existing morphemes to infer the meaning of the unknown word. This technique allows the model to bridge the gap between unfamiliar words and its existing vocabulary, enhancing its ability to handle OOV words effectively
    # source: https://arxiv.org/pdf/2406.08477

  return list_integers

#-----------------

def decode(list_integers, itos): #decode a list of integer into a string
  text = []
  for i in list_integers:
    text.append(itos.get(i))

  text = ' '.join(c for c in text) #delete this line if you want a list of token instead of a str
  return text
    
#-----------------

def get_batch(split, block_size, batch_size, device, train_set, validation_set): #split is either "train" or "eval"
  """
  get_batch() prepares a small random batch of training examples from your dataset either from the training set or validation set (evalaution).
  It takes either the training/validation data randomly slices short sequences (blocks) from it and returns them as input–target pairs for the model.
  
  Each x is a short piece of text (or sequence of numbers), and y is that same piece shifted one position forward — so the model can learn to predict what comes next.
  
  block_size is the length of each sequence (or “chunk”) of data that the model sees at once.
  batch_size is the number of sequences you feed the model at once.
  	- block_size → how many words you read at a time in a sentence.
  	- batch_size → how many different sentences you read in parallel for training.
  
  Example:
  data = [10, 11, 12, 13, 14, 15, 16]
  block_size = 3
  batch_size = 4
  
  - A chunk starting at index 0: x = [10, 11, 12], y = [11, 12, 13]
  - A chunk starting at index 2: x = [12, 13, 14], y = [13, 14, 15]
  
  How the code work:
  - You pick 4(=batch_size) random starting points (ix) in the data.
  - For each start point extract a chunk of length 3(=block_size).
  - Now your batch x has shape [4, 3] → 4 sequences, each of length 3.
  - The corresponding y also has shape [4, 3] (shifted by one token).

  """
  assert split in ["train", "eval"], "split must be 'train' or 'eval'"
  data = train_set if split == "train" else validation_set

  ix = torch.randint(0, len(data) - block_size-1, (batch_size,)) # return a tensor of shape (batch_size) with random values between 0 and len(data) - block_size
  
  x = torch.stack([torch.tensor(data[i:i + block_size]) for i in ix])
  y = torch.stack([torch.tensor(data[i + 1:i + block_size + 1]) for i in ix])

  x, y = x.to(device), y.to(device)
  return x, y

#-----------------
#objective : compute the training/validation loss on several iters ("eval_iters" iterations) 
@torch.no_grad() #we don't want to calculate any gradient with this function
def estimate_loss(m, eval_iters, train_set, evalutation_set, block_size, batch_size, device): 
  """
  We don't want to compute any gradient with this function cause this is just for evaluation not for training:
  - Training uses gradients to update model parameters via backpropagation.
  - Evaluation just measures performance(the loss) on the dataset.
  - Computing gradients in evaluation is unnecessary and wastes memory.
  That's why the decorator @torch.no_grad() Tells PyTorch not to track operations for gradients.
  
  eval_iters is the number of batches you use to estimate the loss during evaluation. Each iteration picks one batch of data and computes its loss. Example:
  - eval_iters = 5
  - batch_size = 32
	  * The function will compute loss on 5 batches of size 32 each.
	  * Then it averages them to estimate the overall loss.
	  * So roughly 160 samples are used to estimate the loss, even if the dataset is bigger.
  
  """
  out = {}
  m.eval() # Switch model to evaluation mode. Disables training-specific features like dropout and batch normalization updates
  # Dropout is a regularization technique used during training to prevent overfitting.
  # During each training step, some neurons are randomly "dropped"(ignored).
  # Suppose you have a hidden layer with 5 neurons: [ N1, N2, N3, N4, N5 ]
  # - If dropout rate = 0.4 -> 40% of neurons are turned off randomly in this batch.
  # - Example: N2 and N5 are dropped -> only N1, N3, N4 are used for this step.
  # - In the next batch, a different random subset may be dropped.
  for split in ["train", "eval"]: # we calculate the loss on both the training set and validation set
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
      X, Y = get_batch(split, block_size, batch_size, device, train_set, evalutation_set)
      logits, loss = m(X, Y)
      losses[k] = loss.item()
    out[split] = losses.mean()
  m.train()
  return out
#-----------------

class WeightManager: #class to manage the savings of the weigths
    """
    Helper class to save and load the weights of the PyTorch model. It help  us to store a trained model on disk and reload it later without retraining.
    """
    def __init__(self, file_path):
        self.file_path = file_path

    def save_weights(self, model):
        # model.state_dict() is a dictionary containing all the model’s parameters (weights and biases).
        torch.save(model.state_dict(), self.file_path)

    def load_weights(self, model):
        # torch.load(self.file_path) loads the saved weights from the file.
        # model.load_state_dict(...) copies them into the model.
        # model.eval() puts the model in evaluation mode disabling training-specific features like dropout or batch normalization updates.
        model.load_state_dict(torch.load(self.file_path))
        model.eval()  # Set the model to evaluation mode

