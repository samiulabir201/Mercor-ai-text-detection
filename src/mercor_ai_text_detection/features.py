from __future__ import annotations

import re
from typing import List, Tuple

import numpy as np
import pandas as pd

try:
    from textblob import TextBlob  # type: ignore
    TEXTBLOB_AVAILABLE = True
except Exception:  # pragma: no cover
    TEXTBLOB_AVAILABLE = False


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"[.!?]+", str(text))
    return [seg.strip() for seg in parts if seg.strip()]


def _split_words(text: str) -> List[str]:
    return str(text).strip().split()


def _word_stats(words: List[str]) -> Tuple[float, float, float]:
    if not words:
        return 0.0, 0.0, 0.0
    lens = np.array([len(w) for w in words], dtype=float)
    return float(lens.mean()), float(lens.std()), float(np.median(lens))


def _lexical_richness(words: List[str]) -> Tuple[float, float, float, float]:
    if not words:
        return 0.0, 0.0, 0.0, 0.0
    series = pd.Series([w.lower() for w in words])
    freq = series.value_counts()
    n = len(series)
    v = len(freq)
    hapax = (freq == 1).sum()
    dis = (freq == 2).sum()
    ttr = v / n
    m2 = float(np.sum(freq.values.astype(float) ** 2))
    yules_k = 1e4 * (m2 - n) / (n**2) if n > 0 else 0.0
    return float(ttr), float(hapax / n), float((hapax + dis) / n), float(yules_k)


def _reading_difficulty(text: str) -> Tuple[float, float]:
    txt = str(text)
    sents = _split_sentences(txt)
    words = _split_words(txt)
    if not sents or not words:
        return 0.0, 0.0
    n_s = len(sents)
    n_w = len(words)
    syllables = 0
    for w in words:
        syllables += len(re.findall(r"[aeiouyAEIOUY]+", w))
    flesch = 206.835 - 1.015 * (n_w / n_s) - 84.6 * (syllables / n_w)
    subords = re.findall(
        r"\b(that|which|who|when|where|while|although|because|if|though)\b",
        txt.lower(),
    )
    clause_rate = len(subords) / n_s
    return float(flesch), float(clause_rate)


AI_CONNECTORS = [
    "in conclusion",
    "in summary",
    "furthermore",
    "moreover",
    "additionally",
    "however",
    "therefore",
    "thus",
    "consequently",
    "as a result",
    "on the other hand",
    "for instance",
    "for example",
    "it is important to note",
    "it is worth noting",
    "that being said",
    "in other words",
    "specifically",
    "namely",
]

FORMAL_LEXICON = [
    "utilize",
    "facilitate",
    "implement",
    "methodology",
    "paradigm",
    "leverage",
    "robust",
    "optimal",
    "enhance",
    "demonstrate",
    "framework",
    "significant",
    "subsequently",
    "moreover",
    "furthermore",
]

PASSIVE_HINTS = [
    "is made",
    "was made",
    "is given",
    "was given",
    "is shown",
    "was shown",
    "is considered",
    "was considered",
    "is described",
    "was described",
    "by the",
]

DISCLAIMER_PHRASES = [
    "as an ai",
    "as a language model",
    "cannot provide",
    "i do not have access",
    "i am unable to",
]


def build_stylometric_features(
    df: pd.DataFrame,
    use_textblob: bool = True,
) -> pd.DataFrame:
    """Compute stylometric & structural features.

    Parameters
    ----------
    df : DataFrame with an 'answer' column.
    use_textblob : if True, and TextBlob is installed, sentiment features are computed.
                   Otherwise they are set to 0.0.
    """
    texts = df["answer"].fillna("").astype(str).tolist()
    feats = {
        "text_len": [],
        "word_count": [],
        "sent_count": [],
        "avg_word_len": [],
        "std_word_len": [],
        "median_word_len": [],
        "sent_len_mean": [],
        "sent_len_std": [],
        "sent_len_max": [],
        "sent_len_min": [],
        "comma_count": [],
        "qmark_count": [],
        "exclam_count": [],
        "period_count": [],
        "colon_count": [],
        "semicolon_count": [],
        "quote_count": [],
        "apostrophe_count": [],
        "dash_count": [],
        "ellipsis_count": [],
        "paren_count": [],
        "punct_diversity": [],
        "punct_ratio": [],
        "unique_words": [],
        "ttr": [],
        "hapax_ratio": [],
        "hapax_dis_ratio": [],
        "yule_k": [],
        "short_word_cnt": [],
        "long_word_cnt": [],
        "very_long_word_cnt": [],
        "max_word_len": [],
        "min_word_len": [],
        "word_len_std2": [],
        "caps_letters": [],
        "caps_ratio": [],
        "all_caps_words": [],
        "title_words": [],
        "title_ratio": [],
        "digit_count": [],
        "digit_ratio": [],
        "special_char_count": [],
        "paragraph_count": [],
        "avg_paragraph_len": [],
        "repeated_words": [],
        "max_word_frequency": [],
        "consecutive_duplicates": [],
        "word_length_uniformity": [],
        "sentence_length_uniformity": [],
        "burstiness": [],
        "ai_connector_density": [],
        "formal_word_ratio": [],
        "passive_voice_ratio": [],
        "disclaimer_density": [],
        "sentence_start_diversity": [],
        "flesch_reading_ease": [],
        "clause_rate": [],
        "sentiment_polarity": [],
        "sentiment_subjectivity": [],
    }

    for txt in texts:
        sents = _split_sentences(txt)
        words = _split_words(txt)
        lower = [w.lower() for w in words]
        n_char = len(txt)
        n_word = len(words)

        feats["text_len"].append(n_char)
        feats["word_count"].append(n_word)
        feats["sent_count"].append(len(sents))

        mean_w, std_w, med_w = _word_stats(words)
        feats["avg_word_len"].append(mean_w)
        feats["std_word_len"].append(std_w)
        feats["median_word_len"].append(med_w)

        sent_lens = [len(_split_words(s)) for s in sents] or [0]
        sent_arr = np.array(sent_lens, dtype=float)
        feats["sent_len_mean"].append(float(sent_arr.mean()))
        feats["sent_len_std"].append(float(sent_arr.std()))
        feats["sent_len_max"].append(int(sent_arr.max()))
        feats["sent_len_min"].append(int(sent_arr.min()))

        feats["comma_count"].append(txt.count(","))
        feats["qmark_count"].append(txt.count("?"))
        feats["exclam_count"].append(txt.count("!"))
        feats["period_count"].append(txt.count("."))
        feats["colon_count"].append(txt.count(":"))
        feats["semicolon_count"].append(txt.count(";"))
        feats["quote_count"].append(txt.count('"'))
        feats["apostrophe_count"].append(txt.count("'"))
        feats["dash_count"].append(txt.count("-"))
        feats["ellipsis_count"].append(txt.count("..."))
        feats["paren_count"].append(txt.count("(") + txt.count(")"))

        punct_chars = [ch for ch in txt if ch in ".,;:!?\"'-()[]{}"]
        feats["punct_diversity"].append(len(set(punct_chars)))
        feats["punct_ratio"].append(len(punct_chars) / (n_char + 1e-6))

        ttr, h_ratio, hd_ratio, yk = _lexical_richness(words)
        feats["unique_words"].append(len(set(lower)))
        feats["ttr"].append(ttr)
        feats["hapax_ratio"].append(h_ratio)
        feats["hapax_dis_ratio"].append(hd_ratio)
        feats["yule_k"].append(yk)

        short = sum(1 for w in words if 1 <= len(w) <= 3)
        long_ = sum(1 for w in words if 8 <= len(w) <= 10)
        vlong = sum(1 for w in words if len(w) > 10)
        feats["short_word_cnt"].append(short)
        feats["long_word_cnt"].append(long_)
        feats["very_long_word_cnt"].append(vlong)

        if words:
            wlens = np.array([len(w) for w in words], dtype=float)
            feats["max_word_len"].append(int(wlens.max()))
            feats["min_word_len"].append(int(wlens.min()))
            feats["word_len_std2"].append(float(wlens.std()))
        else:
            feats["max_word_len"].append(0)
            feats["min_word_len"].append(0)
            feats["word_len_std2"].append(0.0)

        cap_letters = sum(1 for ch in txt if ch.isupper())
        feats["caps_letters"].append(cap_letters)
        feats["caps_ratio"].append(cap_letters / (n_char + 1e-6))
        all_caps = sum(1 for w in words if w.isupper() and len(w) > 1)
        title_case = sum(1 for w in words if w.istitle())
        feats["all_caps_words"].append(all_caps)
        feats["title_words"].append(title_case)
        feats["title_ratio"].append(title_case / (n_word + 1e-6))

        digits = sum(1 for ch in txt if ch.isdigit())
        feats["digit_count"].append(digits)
        feats["digit_ratio"].append(digits / (n_char + 1e-6))
        specials = sum(1 for ch in txt if not (ch.isalnum() or ch.isspace()))
        feats["special_char_count"].append(specials)

        paras = [p for p in txt.split("\n\n") if p.strip()]
        feats["paragraph_count"].append(len(paras))
        feats["avg_paragraph_len"].append(n_word / (len(paras) + 1e-6))

        if lower:
            freq = pd.Series(lower).value_counts()
            feats["repeated_words"].append(int((freq > 1).sum()))
            feats["max_word_frequency"].append(int(freq.max()))
            consec = sum(
                1 for i in range(len(lower) - 1) if lower[i] == lower[i + 1]
            )
            feats["consecutive_duplicates"].append(consec)
            wl_arr = np.array([len(w) for w in lower], dtype=float)
            feats["word_length_uniformity"].append(float(1.0 / (wl_arr.std() + 0.1)))
        else:
            feats["repeated_words"].append(0)
            feats["max_word_frequency"].append(0)
            feats["consecutive_duplicates"].append(0)
            feats["word_length_uniformity"].append(0.0)

        if len(sent_lens) > 1:
            s_std = float(np.std(sent_lens))
            feats["sentence_length_uniformity"].append(1.0 / (s_std + 0.1))
        else:
            feats["sentence_length_uniformity"].append(0.0)

        feats["burstiness"].append(
            float(np.var(sent_lens) / (np.mean(sent_lens) + 1e-6))
        )

        low_txt = txt.lower()
        feats["ai_connector_density"].append(
            sum(1 for ph in AI_CONNECTORS if ph in low_txt) / (n_word + 1e-6)
        )
        feats["formal_word_ratio"].append(
            sum(1 for fw in FORMAL_LEXICON if fw in low_txt) / (n_word + 1e-6)
        )
        feats["passive_voice_ratio"].append(
            sum(1 for ph in PASSIVE_HINTS if ph in low_txt) / (n_word + 1e-6)
        )
        feats["disclaimer_density"].append(
            sum(1 for ph in DISCLAIMER_PHRASES if ph in low_txt) / (n_word + 1e-6)
        )

        starts = []
        for s in sents:
            sw = _split_words(s)
            if sw:
                starts.append(sw[0].lower())
        feats["sentence_start_diversity"].append(
            len(set(starts)) / (len(starts) + 1e-6) if starts else 0.0
        )

        flesch, cr = _reading_difficulty(txt)
        feats["flesch_reading_ease"].append(flesch)
        feats["clause_rate"].append(cr)

        if use_textblob and TEXTBLOB_AVAILABLE:
            tb = TextBlob(txt)
            feats["sentiment_polarity"].append(float(tb.sentiment.polarity))
            feats["sentiment_subjectivity"].append(float(tb.sentiment.subjectivity))
        else:
            feats["sentiment_polarity"].append(0.0)
            feats["sentiment_subjectivity"].append(0.0)

    feat_df = pd.DataFrame(feats, index=df.index)
    return feat_df


class BenfordFeatures:
    """Benford-style numeric features over text-derived sequences."""

    def __init__(self) -> None:
        self.target_dist = np.array(
            [np.log10(1 + 1 / d) for d in range(1, 10)], dtype=float
        )

    @staticmethod
    def _first_digit_array(values: List[float]) -> np.ndarray:
        vals = np.asarray(values, dtype=float)
        vals = vals[np.isfinite(vals) & (vals > 0)]
        if vals.size == 0:
            return np.array([], dtype=int)
        return np.array([int(str(int(v))[0]) for v in vals], dtype=int)

    def _metrics(self, arr: np.ndarray) -> Tuple[float, float, float, float]:
        if arr.size == 0:
            return 0.0, 0.0, 0.0, 0.0
        counts = np.array([(arr == d).sum() for d in range(1, 10)], dtype=float)
        n = counts.sum()
        obs = counts / max(n, 1.0)
        exp = self.target_dist
        chi2 = np.sum((counts - exp * n) ** 2 / (exp * n + 1e-8))
        l1 = float(np.sum(np.abs(obs - exp)))
        kl = float(np.sum(obs * np.log((obs + 1e-12) / (exp + 1e-12))))
        ent = float(-np.sum(obs * np.log(obs + 1e-12)))
        return float(chi2), float(l1), float(kl), float(ent)

    def transform(self, texts: List[str]) -> pd.DataFrame:
        rows = []
        for txt in texts:
            s = str(txt)
            words = _split_words(s)
            wlens = [len(w) for w in words]
            sents = _split_sentences(s)
            sent_lens = [len(_split_words(seg)) for seg in sents]
            punct_positions = [i for i, c in enumerate(s) if c in ".,;:!?"]

            fd_word = self._first_digit_array(wlens)
            fd_sent = self._first_digit_array(sent_lens)
            fd_pos = self._first_digit_array(punct_positions)
            fd_chars = self._first_digit_array([len(s)])

            chi_w, l1_w, kl_w, ent_w = self._metrics(fd_word)
            chi_s, l1_s, kl_s, ent_s = self._metrics(fd_sent)
            chi_p, l1_p, kl_p, ent_p = self._metrics(fd_pos)
            chi_c, l1_c, kl_c, ent_c = self._metrics(fd_chars)

            rows.append(
                {
                    "benford_chi_word": chi_w,
                    "benford_l1_word": l1_w,
                    "benford_kl_word": kl_w,
                    "benford_ent_word": ent_w,
                    "benford_chi_sent": chi_s,
                    "benford_l1_sent": l1_s,
                    "benford_kl_sent": kl_s,
                    "benford_ent_sent": ent_s,
                    "benford_chi_punct": chi_p,
                    "benford_l1_punct": l1_p,
                    "benford_kl_punct": kl_p,
                    "benford_ent_punct": ent_p,
                    "benford_chi_char": chi_c,
                    "benford_l1_char": l1_c,
                    "benford_kl_char": kl_c,
                    "benford_ent_char": ent_c,
                }
            )
        return pd.DataFrame(rows)
