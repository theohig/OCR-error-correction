# Character alignment
# Since this iteration uses synthetic errors, the character alignment is preserved.
# This will change as OCR errors often cause word/character shifts.

def align_characters(original_text: str, corrected_text: str) -> str:
    if len(original_text) != len(corrected_text):
        raise ValueError("Original and corrected text must have the same length")

    alignment: list[Tuple[int, int]] = []
    for i in range(len(original_text)):
        alignment.append((original_text[i], corrected_text[i]))
    return alignment

from collections import defaultdict

class TranslationModel:
    def __init__(self, smoothing: float = 0.01):
        self.char_pairs = defaultdict(lambda: defaultdict(float))
        self.char_totals = defaultdict(float)
        self.smoothing = smoothing
        self.vocabulary = set()
        self.reverse_lookup = defaultdict(lambda: defaultdict(float))

    def train(self, alignment: list[tuple[int, int]]):
        for  clean_char , corrupted_char in alignment:
            # Count char pairs => count(clean, corrupted), i.e. lit how many times ('e','3') occurs
            self.char_pairs[clean_char][corrupted_char] += 1

            # Count clean characters => count(clean), i.e. lit how many times 'e' occurs in the clean value
            self.char_totals[clean_char] += 1

            self.vocabulary.add(clean_char)
            self.vocabulary.add(corrupted_char)

        for clean_char in self.char_pairs:
            for corrupted_char in self.char_pairs[clean_char]:
                # char_pairs is a dictionary of dictionaries with the value as a float
                # to find the probability of a corrupted character when a given a clean character (note: this is the inverse of correcting errors, i.e. what is the most likely correction for a given corrupted character)
                # that is P(corrupted | clean) = P(clean, corrupted) / P(clean)
                # smoothing must be added so no probability is 0
                # e.g. if the model encounters ('o','9') => 0
                # this would mean that this combination is impossible, but it is not.
                # therefore a smoothing constant is added to ensure that the probability is not 0

                # making the final formula: P(corrupted | clean) = (count(clean, corrupted) + smoothing) / (count(clean) + len(vocabulary) * smoothing)
                # the denominator smoothing constant is multiplied by the vocabulary size to ensure the total probability is 1
                
                self.char_pairs[clean_char][corrupted_char] = (self.char_pairs[clean_char][corrupted_char] + self.smoothing) / (self.char_totals[clean_char] + len(self.vocabulary) * self.smoothing)

                # char_pairs now contains the probability of a corrupted character when a given a clean character
                # this can be compared with the values given in the synthetic error generator

                # creating reverse lookup for the inverse of the problem, i.e. what is the most likely correction for a given corrupted character
                #apply bayes theorem to the reverse lookup

                # Bayes theorem => P(A|B) = P(B|A) * P(A) / P(B)
                # here => P(clean|corrupted) = P(corrupted|clean) * P(clean) / P(corrupted)
                # because P(corrupted) is the same for each candidate clean character (o -> 0, O -> 0, etc.)
                # as we are picking the most likely candidate a common divisor can be ignored 1 < 2 < 3 -> 1/2 < 2/2 < 3/2
                # therefore the probability is not exactly correct, but the argmax candidate will remain the same
                # therefore it can be simplified to P(clean|corrupted) ~ P(corrupted|clean) * P(clean)

                # self.char_pairs[clean_char][corrupted_char] = P(corrupted|clean)
                # self.char_totals[clean_char] = P(clean)
                
                self.reverse_lookup[corrupted_char][clean_char] = self.char_pairs[clean_char][corrupted_char] * self.char_totals[clean_char]

clean_file = 'datasets/tetrabiblos.txt'
corrupted_file = 'datasets/tetrabiblos_corrupted.txt'

with open(clean_file, 'r', encoding='utf-8') as clean_file:
    clean_text = clean_file.read()

with open(corrupted_file, 'r', encoding='utf-8') as corrupted_file:
    corrupted_text = corrupted_file.read()

alignment = align_characters(clean_text, corrupted_text)
tm = TranslationModel()
tm.train(alignment)

# This is to compliment the translation model, which gives us P(corrupted | clean), this will give us P(clean | context)
# That is what is the most likely char given the previous context
# This model will take in n characters and give us the probability of the next character, if the context is not found, it will use the previous n-1 characters recursively
import math
class CharacterLanguageModel:
    def __init__(self,n : int = 5, smoothing : float = 0.01):
        self.n = n
        self.smoothing = smoothing
        self.ngram_counts = {}

        # initialize n-gram counts
        for i in range(n + 1):
            self.ngram_counts[i] = defaultdict(lambda: defaultdict(int))

        self.context_totals = {}
        for i in range(n + 1):
            self.context_totals[i] = defaultdict(int)

        self.vocabulary = set()

    def train(self, text: str):
        self.total_chars = len(text)
    
        # This loop builds each of the n-gram models, e.g. n = 5, this is building the 5-gram model, 4-gram model, etc.
        for order in range(1, self.n + 1):


            for i in range(self.total_chars):
                # Get start index of the context and fetch the context text
                start = max(0, i - order + 1)
                context = text[start:i]

                char = text[i]
                self.vocabulary.add(char)

                if i >= order - 1:
                    # 'the brown dog' starting with the char being 'w' with an order of 3 (trigram)
                    # would add 1 to the count of [3]['bro']['w']
                    # that is, w occurred after the context 'bro'
                    # for the context of 'th' you would expect the char 'e' to have a high count
                    self.ngram_counts[order][context][char] += 1
                    self.context_totals[order][context] += 1

        vocabulary_size = len(self.vocabulary)
        for order in range(1, self.n + 1):
            for context in self.ngram_counts[order]:
                for char in self.ngram_counts[order][context]:
                    count = self.ngram_counts[order][context][char]
                    total = self.context_totals[order][context]

                    # Converting the counts into probabilities by dividing by total count and adding smoothing
                    self.ngram_counts[order][context][char] = (count + self.smoothing) / (total + vocabulary_size * self.smoothing)

    def get_probability(self, context: str, char: str) -> float:
        if len(context) >= self.n:
            # if the context is larger than the n-gram, truncate to the last n-1 characters
            context = context[-(self.n-1):]
        return self._backoff(context,char,len(context) + 1)

    # This is a recursive function that will navigate the model to locate a match of context, if not found, it will shorten the context by one character and try again
    # Basically a recursive tree search on the model
    def _backoff(self, context: str, char: str, order: int) -> float:
        # if its a unigram just return the probability of the char in the vocabulary
        if order <= 1:
            return 1.0 / len(self.vocabulary) if self.vocabulary else 0.0
        
        # context found in counts
        # e.g. context = 'bro' char = 'w' order = 3, just return the already calculated probablility
        if context in self.ngram_counts[order]:
            if char in self.ngram_counts[order][context]:
                return self.ngram_counts[order][context][char]

        # Not found
        # Shorten context by one char, or return nothing if context is 1
        # remove the first character from the context, as it is 'oldest'
        shortened_context = context[1:] if len(context) > 1 else ""

        backoff_weight = 0.4

        if context in self.context_totals[order] and self.context_totals[order][context] > 0:
            # Context seen but the char was not found
            # Combine the probability of the longer context with the backoff, give the longer context more weight as it is more trustworthy 
            # (1 - backoff_weight) * smoothed_probability + backoff_weight * probability of the shorter context

            return (1 - backoff_weight) * (self.smoothing / (self.context_totals[order][context] + self.smoothing * len(self.vocabulary))) + backoff_weight * self._backoff(shortened_context, char, order - 1)
        else:
            # Context is never seen, do a full backoff
            return self._backoff(shortened_context, char, order - 1)


# The two models must be combined to make the final score

class SMTDecoder:
    def __init__(self, translation_model: TranslationModel, language_model: CharacterLanguageModel, translation_model_weight: float = 0.5, language_model_weight: float = 0.5):
        self.translation_model = translation_model
        self.language_model = language_model
        self.translation_model_weight = translation_model_weight
        self.language_model_weight = language_model_weight

    def score(self, clean_char: str, corrupted_char: str, context: str) -> float:
        if clean_char in self.translation_model.char_pairs and corrupted_char in self.translation_model.char_pairs[clean_char]:
            translation_score = self.translation_model.char_pairs[clean_char][corrupted_char]
        else:
            # Assign arbitrary low score
            translation_score = 0.0000001
        
        language_model_score = self.language_model.get_probability(context, clean_char)

        translation_score = math.log(translation_score) if translation_score > 0 else -float('inf')

        language_model_score = math.log(language_model_score) if language_model_score > 0 else -float('inf')

        return self.translation_model_weight * translation_score + self.language_model_weight * language_model_score

    def decode(self, corrupted_text: str) -> str:
        corrected_text = []

        for i, corrupted_char in enumerate(corrupted_text):
            # use already decoded characters as context
            context_start = max(0, i - self.language_model.n + 1) # same as the language model training loop
            context = ''.join(corrected_text[context_start:i])

            # get translation model candidates
            if corrupted_char in self.translation_model.reverse_lookup:
                candidates = self.translation_model.reverse_lookup[corrupted_char].keys()
            else:
                # never seen before keep as is
                candidates = [corrupted_char]

            # set best char/score to lowest possible score
            best_char = corrupted_char
            best_score = -float('inf')

            for clean_char in candidates:
                score = self.score(clean_char, corrupted_char, context)

                if score > best_score:
                    best_score = score
                    best_char = clean_char
            
            corrected_text.append(best_char)

        return ''.join(corrected_text)

translation_model = TranslationModel(smoothing=0.01)
language_model = CharacterLanguageModel(n=5, smoothing=0.01)

alignment = align_characters(clean_text, corrupted_text)
translation_model.train(alignment)
language_model.train(clean_text)

decoder = SMTDecoder(translation_model, language_model, translation_model_weight=0.4, language_model_weight=0.6)

sample_corrupted_text = corrupted_text[1000:2000]
sample_corrected_text = decoder.decode(sample_corrupted_text)
sample_correct_text = clean_text[1000:2000]

def accuracy(correct_text: str, corrected_text: str) -> float:
    if len(correct_text) != len(corrected_text):
        raise ValueError("Correct and corrected text must have the same length")
    
    correct_chars = 0
    for i in range(len(correct_text)):
        if correct_text[i] == corrected_text[i]:
            correct_chars += 1
    return correct_chars / len(correct_text)

print(f"Accuracy: {accuracy(sample_correct_text, sample_corrected_text)}")