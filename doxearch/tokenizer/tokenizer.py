from abc import ABC, abstractmethod


class Tokenizer(ABC):
    @abstractmethod
    def tokenize(self, text: str) -> list[str]:
        """Tokenize a single text.

        Args:
            text: Input text to tokenize

        Returns:
            List of tokens
        """

    def tokenize_batch(self, texts: list[str], n_process: int = 1) -> list[list[str]]:
        """Tokenize multiple texts.

        Default implementation processes texts sequentially and ignores
        `n_process`. Implementations that can batch/parallelize more
        efficiently (e.g. via an underlying NLP pipeline) should override
        this.

        Args:
            texts: Input texts to tokenize
            n_process: Hint for how many processes an implementation may use
                internally for batch tokenization (1 = no parallelism)

        Returns:
            List of token lists, one per input text, in the same order
        """
        return [self.tokenize(text) for text in texts]
