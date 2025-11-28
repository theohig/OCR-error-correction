import random
from typing import List

# Using class to help with readability when declaring the corruptions
class SyntheticCorruption:
    def __init__(self, replace_char: str, replace_with: str, probability: float):
        self.replace_char = replace_char
        self.replace_with = replace_with
        self.probability = probability

def apply_corruptions(
    input_file_path: str,
    corruptions: List[SyntheticCorruption],
    output_file_path: str,
    chunk_size: int = 1024 * 1024  
) -> None:
    for corruption in corruptions:
        if not 0 <= corruption.probability <= 1:
            raise ValueError(f"Probability must be between 0 and 1, got {corruption.probability}")
    
    # lookup ensures faster character matching
    # Makes SyntheticCorruption somewhat redundant
    corruption_map = {}
    for corruption in corruptions:
        if(corruption.replace_char not in corruption_map):
            corruption_map[corruption.replace_char] = corruption
    
    with open(input_file_path, 'r', encoding='utf-8', buffering=chunk_size) as input_file, \
         open(output_file_path, 'w', encoding='utf-8', buffering=chunk_size) as output_file:
        
        while chunk := input_file.read(chunk_size):
            
            result_chars = []
            for char in chunk:
                if char in corruption_map:
                    if random.random() < corruption_map[char].probability:
                        result_chars.append(corruption_map[char].replace_with)
                    else:
                        result_chars.append(char)
                else:
                    result_chars.append(char)
            
            output_file.write(''.join(result_chars))

# Common substitutions when using OCR on Fraktur font: https://www.pgdp.net/wiki/Common_Fraktur_OCR_errors
# Followed by basic number substitutions
high_corruption_rate = 0.07
medium_corruption_rate = 0.035
low_corruption_rate = 0.00175
corruptions = [
    SyntheticCorruption('a','u', low_corruption_rate),
    SyntheticCorruption('a','n', low_corruption_rate),
    SyntheticCorruption('u','a', low_corruption_rate),
    SyntheticCorruption('u','n', low_corruption_rate),
    SyntheticCorruption('n','u', low_corruption_rate),
    SyntheticCorruption('n','a', low_corruption_rate),
    SyntheticCorruption('t','k', low_corruption_rate),
    SyntheticCorruption('k','t', low_corruption_rate),
    SyntheticCorruption('M','W', medium_corruption_rate),
    SyntheticCorruption('W','M', medium_corruption_rate),
    SyntheticCorruption('A','U', medium_corruption_rate),
    SyntheticCorruption('U','A', medium_corruption_rate),
    SyntheticCorruption('1','l', high_corruption_rate),
    SyntheticCorruption('l','1', high_corruption_rate),
    SyntheticCorruption('0','o', high_corruption_rate),
    SyntheticCorruption('o','0', high_corruption_rate),
    SyntheticCorruption('3','e', high_corruption_rate),
    SyntheticCorruption('e','3', high_corruption_rate),
    SyntheticCorruption('4','a', high_corruption_rate),
    SyntheticCorruption('5','s', high_corruption_rate),
    SyntheticCorruption('s','5', high_corruption_rate),
    SyntheticCorruption('7','t', high_corruption_rate),
]

# Dataset is Ptolemy's Tetrabiblos with the preface, table of contents, and epilogue removed
apply_corruptions('datasets/tetrabiblos.txt', corruptions, 'datasets/tetrabiblos_corrupted.txt')

# Worth noting: this preserves the original sentence and word alignments reducing the complexity of the first draft.