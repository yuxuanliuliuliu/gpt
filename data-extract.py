import os
from datasets import load_dataset
from tqdm import tqdm
import concurrent.futures
import random

def process_text_example(args):
    """Equivalent to your process_file function"""
    text, output_file = args
    
    try:
        with open(output_file, "a", encoding="utf-8") as outfile:
            outfile.write(text + '\n')
        
        characters = set(text)
        return characters
    except Exception:
        return set()

def load_all_dataset_texts():
    """Equivalent to your xz_files_in_dir - loads ALL texts from dataset (no limit)"""
    print("Loading ENTIRE OpenWebText dataset (this will take hours)...")
    
    try:
        dataset = load_dataset("Skylion007/openwebtext", streaming=True)
        data_stream = dataset['train']
    except:
        print("OpenWebText failed, using WikiText as fallback...")
        dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        data_stream = dataset
    
    texts = []
    
    # NO LIMIT - process entire dataset (equivalent to getting all .xz files)
    for i, example in enumerate(tqdm(data_stream, desc="Loading all texts from entire dataset")):
        try:
            text = example['text']
            # Basic encoding check
            text.encode('utf-8', errors='strict')
            texts.append(text)
            
            # Progress updates every 100K examples
            if i % 100000 == 0 and i > 0:
                print(f"Loaded {i:,} examples so far...")
                
        except:
            continue
    
    print(f"Loaded {len(texts):,} total examples from entire dataset")
    return texts

def process_examples_in_parallel(texts, output_file):
    """Equivalent to your process_files_in_parallel function"""
    vocab = set()
    
    print(f"Processing {len(texts):,} examples in parallel...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
        args = [(text, output_file) for text in texts]
        for characters in tqdm(executor.map(process_text_example, args), total=len(texts), desc="Processing"):
            vocab.update(characters)
    
    return vocab

def process_full_dataset_streaming():
    """Streaming version with 1% sampling (equivalent to your original logic)"""
    print("Processing ENTIRE dataset with streaming + 1% sampling...")
    
    try:
        dataset = load_dataset("Skylion007/openwebtext", streaming=True)
        data_stream = dataset['train']
    except:
        print("OpenWebText failed, using WikiText...")
        dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        data_stream = dataset
    
    output_file_train = "output_train.txt"
    output_file_val = "output_val.txt" 
    vocab_file = "vocab.txt"
    
    # Clear output files
    open(output_file_train, 'w').close()
    open(output_file_val, 'w').close()
    
    vocab = set()
    train_count = 0
    val_count = 0
    sample_rate = 0.01  # 1% sampling (same as your original)
    
    with open(output_file_train, "a", encoding="utf-8") as train_file, \
         open(output_file_val, "a", encoding="utf-8") as val_file:
        
        for i, example in enumerate(tqdm(data_stream, desc="Streaming entire dataset")):
            try:
                text = example['text']
                text.encode('utf-8', errors='strict')
                
                # Apply 1% sampling first (same as your original sampling logic)
                if random.random() > sample_rate:
                    continue
                
                # 90/10 split on sampled data
                if i % 10 == 0:  # 10% validation
                    val_file.write(text + '\n')
                    val_count += 1
                else:  # 90% training
                    train_file.write(text + '\n')
                    train_count += 1
                
                # Update vocabulary
                vocab.update(set(text))
                
                # Progress updates
                if (train_count + val_count) % 1000 == 0 and (train_count + val_count) > 0:
                    print(f"Sampled {train_count + val_count:,} examples. Train: {train_count:,}, Val: {val_count:,}")
                    
            except:
                continue
    
    # Save vocabulary
    with open(vocab_file, "w", encoding="utf-8") as vfile:
        for char in sorted(vocab):
            vfile.write(char + '\n')
    
    print(f"Complete! Train: {train_count:,}, Val: {val_count:,}, Vocab: {len(vocab):,}")
    return vocab

# Main code - STREAMING VERSION (equivalent to your original)
if __name__ == "__main__":
    print("Full Dataset Processing - Streaming Version")
    print("=" * 50)
    
    # Process using streaming with 1% sampling (same logic as original)
    process_full_dataset_streaming()