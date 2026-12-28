"""Small open LLM wrapper: greedy answers with token log-probabilities, and sampled answers."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "Answer the question with only the short answer (a few words). Do not explain."


class LLM:
    def __init__(self, name: str = "Qwen/Qwen2.5-1.5B-Instruct", dtype: torch.dtype = torch.float32):
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
        self.model.eval()

    def _encode(self, system: str, users: list[str]) -> dict:
        msgs = [self.tok.apply_chat_template(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    tokenize=False, add_generation_prompt=True)
                for user in users]
        return self.tok(msgs, return_tensors="pt", padding=True)

    def _prompts(self, questions: list[str], contexts: list[str] | None = None) -> dict:
        users = []
        for i, q in enumerate(questions):
            user = q if contexts is None else f"Facts from a knowledge graph:\n{contexts[i]}\n\nQuestion: {q}"
            users.append(user)
        return self._encode(SYSTEM, users)

    def _generate_greedy(self, enc: dict, max_new_tokens: int) -> tuple[list[str], list[float], list[float]]:
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  output_scores=True, return_dict_in_generate=True,
                                  pad_token_id=self.tok.pad_token_id)
        gen = out.sequences[:, enc["input_ids"].shape[1]:]
        scores = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        mask = gen != self.tok.pad_token_id
        logp_sum = torch.where(mask, scores, 0.0).sum(1)
        logp_mean = logp_sum / mask.sum(1).clamp(min=1)
        answers = self.tok.batch_decode(gen, skip_special_tokens=True)
        return [a.strip() for a in answers], logp_mean.tolist(), logp_sum.tolist()

    @torch.no_grad()
    def greedy(self, questions, contexts=None, max_new_tokens=16):
        """Return (answers, mean token log-prob, sum token log-prob)."""
        return self._generate_greedy(self._prompts(questions, contexts), max_new_tokens)

    @torch.no_grad()
    def complete(self, system: str, users: list[str], max_new_tokens: int = 32):
        """Greedy completion of arbitrary prompts: (texts, mean token log-prob, sum token log-prob)."""
        return self._generate_greedy(self._encode(system, users), max_new_tokens)

    @torch.no_grad()
    def sample(self, questions, k=5, temperature=1.0, max_new_tokens=16):
        """Return k sampled answers per question."""
        enc = self._prompts(questions)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                                  temperature=temperature, top_p=1.0, top_k=0, num_return_sequences=k,
                                  pad_token_id=self.tok.pad_token_id)
        answers = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        answers = [a.strip() for a in answers]
        return [answers[i * k:(i + 1) * k] for i in range(len(questions))]
