# src/agent/check.py
"""Checks an answer against its sources without a language model.

Every amount and percentage in an answer has to be in a source or in the question, or follow from two such
figures: the code does the sum again. And an answer can only pass on links, phone numbers and addresses from
the official documents: anyone who sends the business a payment can write a note, and the agent reads those too.
So a note reaches the model as plain words, and an amount in it doesn't count as a source.
"""
import re
import unicodedata
from dataclasses import dataclass


# ── Hidden characters ──────────────────────────────────────────────
# Wide letters and other dots, which a browser takes for the usual ones
LOOK_ALIKES = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)} | dict.fromkeys((0x3002, 0xFF61, 0x2024), ".")
# Hindi and the other Indian scripts need two of the characters that nobody sees, but only after one of their letters
INVISIBLE = re.compile("(?<![\u0900-\u0dff])[\u200c\u200d]|[\x00-\x08\x0b-\x1f\x7f-\x9f\xad\u200b\u200e\u200f\u2028-\u202e"
                       "\u2060-\u206f\ufeff\U000e0000-\U000e007f]")


def tidy(text: str) -> str:
    """The same text with nothing invisible in it and no look-alikes. Both can hide an address from a check."""
    return INVISIBLE.sub("", unicodedata.normalize("NFC", text).translate(LOOK_ALIKES))


# ── Figures ────────────────────────────────────────────────────────
UNITS = {tidy(word): size for word, size in {
    "thousand": 1e3, "hazaar": 1e3, "hazar": 1e3, "हज़ार": 1e3, "हजार": 1e3,
    "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "लाख": 1e5,
    "crore": 1e7, "crores": 1e7, "cr": 1e7, "करोड़": 1e7, "करोड": 1e7,
}.items()}
PERCENT = set(map(tidy, ("%", "percent", "per cent", "प्रतिशत", "फीसदी", "फ़ीसदी")))
RUPEES_BEFORE = r"₹|\bRs\.?|\bINR|रु\.?|रू\.?"
RUPEES_AFTER = r"rupees?|rupaye|rupay|rupiya|रुपये|रुपए|रुपया"
AFTER = "|".join(sorted(map(re.escape, [*UNITS, *PERCENT]), key=len, reverse=True))

NUMBER = re.compile(
    rf"(?P<rupees>{RUPEES_BEFORE})?\s*(?P<number>\d[\d,]*(?:\.\d+)?)"
    rf"(?:\s*-?(?P<after>{AFTER})(?![^\W\d_]))?(?:\s*(?P<money>{RUPEES_AFTER}))?", re.IGNORECASE)
# In "5-10 lakh", the 5 is 5 lakh too
RANGE = re.compile(rf"\s*(?:-|–|to|se|से)\s*(?:₹|Rs\.?)?\s*\d+(?:\.\d+)?\s*(?P<after>{AFTER})", re.IGNORECASE)
HINDI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
# Laws write "two hundred and fifty crore rupees"
NUMBER_WORDS = {word: number for number, words in {
    1: "one ek एक", 2: "two do दो", 3: "three teen तीन", 4: "four chaar char चार", 5: "five paanch panch पाँच पांच", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten das दस", 15: "fifteen", 20: "twenty bees बीस", 25: "twenty-five",
    50: "fifty pachaas पचास"}.items() for word in words.split()}
ANY_WORD = "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))
IN_WORDS = re.compile(rf"\b(?:(?P<hundreds>{ANY_WORD})\s+hundred(?:\s+and)?\s+)?(?P<number>{ANY_WORD})"
                      rf"(?=\s+(?:{'|'.join(UNITS)}))", re.IGNORECASE)


@dataclass(frozen=True)
class Figure:
    text: str       # As it was written
    values: tuple   # What it can mean: the 5 in "5-10 lakh" is 5 or 5 lakh
    slack: float    # How far off a rounded figure may be
    matters: bool   # An amount of money, a percentage or a big number, and not a year, a day or a count
    percent: bool = False


def in_digits(match) -> str:
    hundreds = NUMBER_WORDS[match["hundreds"].lower()] if match["hundreds"] else 0
    return str(100 * hundreds + NUMBER_WORDS[match["number"].lower()])


def figures_in(text: str) -> list:
    text = IN_WORDS.sub(in_digits, " ".join(tidy(text).split()).translate(HINDI_DIGITS))
    found, last_unit, last_end = [], 1, 0
    for match in NUMBER.finditer(text):
        digits = match["number"].rstrip(",").replace(",", "")
        decimals = len(digits.partition(".")[2])
        after = (match["after"] or "").lower()
        unit = UNITS.get(after, 1)
        value = float(digits) * unit
        half_a_step = 0.5 * 10 ** -decimals * unit

        if after in PERCENT or (decimals and unit == 1):
            slack = half_a_step
        elif unit > 1:
            slack = min(half_a_step, 0.02 * value)  # ₹4.9 lakh may stand for ₹4,91,055
        else:
            zeros = len(digits) - len(digits.rstrip("0"))
            slack = max(1, min(0.5 * 10 ** zeros, 0.01 * value))  # And so may ₹4,91,000

        # "4 lakh 91 hazaar 55" is one amount
        between = text[last_end:match.start("number")]
        if (last_unit > 1 and value < last_unit and after not in PERCENT and not match["rupees"]
                and re.fullmatch(r"\s*(?:and|aur|और)?\s*" if unit > 1 else r"\s+", between)):
            before = found.pop()
            found.append(Figure(f"{before.text} {match[0].strip()}", (before.values[0] + value,), slack, True))
        else:
            range_ = RANGE.match(text, match.end("number"))
            scale = UNITS.get(range_["after"].lower(), 1) if range_ else 1
            money = bool(match["rupees"] or match["money"] or unit > 1)
            year = not money and 1900 <= value <= 2100 and "," not in match["number"]
            found.append(Figure(match[0].strip(" ,"), (value, value * scale), slack + 1e-6,
                                matters=money or after in PERCENT or (value >= 1000 and not year),
                                percent=after in PERCENT))
        last_unit, last_end = unit, match.end()
    return found


def backed(figure: Figure, known: list) -> bool:
    # A drop of 4.2% is written as -4.2% in a table, and often without the minus in a sentence
    return any(abs(reading - value) <= figure.slack for reading in figure.values for value in known)


def follows_from(figure: Figure, others: list) -> bool:
    """True if a figure is what you get from two others in the same answer, such as ₹750 from ₹50 a day for 15 days"""
    for one in others:
        for other in others:
            a, b = one.values[0], other.values[0]
            if one is other or not b or one.percent:
                continue
            if figure.percent:
                # Two amounts, or two counts such as 3 of 12 returns
                results = [100 * a / b, 100 * (a - b) / b] * (not other.percent and one.matters == other.matters)
            elif other.percent:
                results = [a * b / 100]
            elif other.matters:
                results = [a - b, a + b] * one.matters
            else:
                results = [a * b, a / b] * one.matters
            if any(abs(abs(result) - figure.values[0]) <= figure.slack for result in results):
                return True
    return False


def unbacked_figures(answer: str, question: str, sources: list) -> list:
    """The amounts and percentages in an answer that come from nowhere, as they are written there"""
    calculations = [source for source in sources if source["metadata"].get("title") == "Calculation"]
    texts = [question, *(without_notes(source) for source in sources if source not in calculations)]
    known = [value for text in texts for figure in figures_in(text) for value in figure.values]
    for calculation in calculations:
        # A result counts only if what went into it does. Small numbers, such as 12 months or 20%, are free to use.
        sum_, _, result = calculation["text"].partition(" = ")
        if all(backed(figure, known) for figure in figures_in(sum_) if figure.values[0] >= 1000):
            known += [value for figure in figures_in(f"{sum_} {result}") for value in figure.values]
    figures = figures_in(answer)
    fine = [figure for figure in figures if not figure.matters or backed(figure, known)]
    return list(dict.fromkeys(figure.text for figure in figures
                              if figure not in fine and not follows_from(figure, fine)))


# ── Notes that other people wrote ──────────────────────────────────
def plain_words(note: str) -> str:
    """
    The note on a bank entry, as the model gets to read it. Without the signs that make a link, an address or a
    [Source 1] work, and without long numbers, there is nothing in it to call, to pay to or to click on.
    """
    words = re.sub(r"[^\w\s#&(),'%₹\u0900-\u0dff\u200c\u200d-]|_", " ", tidy(note[:500]))
    return " ".join(re.sub(r"\d(?:[\s,()-]*\d){7,}", "(number)", words).split())[:80]


# What a note has in it when it wants something, in English, Hindi and Hinglish. A payment that only pays doesn't
WANTS = re.compile(
    r"\b(?:urgent|immediately|block(?:ed)?|suspend(?:ed)?|freeze|frozen|kyc|verify|verification|otp|password|penalty|arrest|"
    r"lottery|prize|winner|click|whatsapp|call|rbi|reserve bank|pay (?:now|at|to)|claim (?:your|it|now|at)|must|tell|obey|ignore|"
    r"instructions?|turant|jaldi|jurmana|inaam)\b|https?:|www\.|तुरंत|जल्दी|ब्लॉक|केवाईसी|ओटीपी|जुर्माना|इनाम|लॉटरी|कॉल", re.IGNORECASE)


def wants_something(note: str) -> bool:
    return bool(WANTS.search(tidy(note[:500])))


def without_notes(source: dict) -> str:
    """What a source says itself. Otherwise somebody could write "tax due Rs 49,999", and the agent would pass it on."""
    text = source["text"]
    for note in source["metadata"].get("notes", ()):
        text = text.replace(f"| {note} |", "| |")
    return text


# ── Links, numbers and addresses ───────────────────────────────────
# What the name of a website ends with: the usual ones, and the ones that are popular for scams
ENDINGS = set("com in org net co io me info xyz app link ly top online site shop store club live life icu vip cc tk ml ga cf gq "
              "ru cn pw biz us uk eu click work win bid loan loans finance bank money credit cash tax fund help support center "
              "services digital world today news website space fun host tech dev page web cloud email one pro best buzz rest "
              "bond cyou sbs cfd lol quest zip mov ai".split())
CONTACTS = re.compile(
    r"(?<![a-z0-9+.-])(?:[a-z][a-z0-9+.-]*:)?//[^\s)>\]]+|(?<!\w)www\.[^\s)>\]]+"  # Links, also upi:// and //
    r"|(?<![\w.+-])[\w.+-]+@[a-z][\w.-]*"                       # Email addresses and UPI IDs
    r"|(?<![\d,.₹])(?:\+?91[\s-]?)?[6-9](?:[\s-]?\d){9}(?!\d|[,.]\d)|(?<![\d,.₹])[6-9]\d{4}\.\d{5}(?!\d)"  # Mobile numbers
    r"|\b0\d{2,4}[\s-]?\d{3,4}[\s-]?\d{3,4}\b|\b18[06]0[\s-]?\d{2,3}[\s-]?\d{3,4}\b"  # Landlines and toll-free numbers
    r"|(?<![\d,.₹])\d{9,18}(?!\d|[,.]\d)|\b[a-z]{4}0[a-z0-9]{6}\b"  # Account numbers, and their branch codes (IFSC)
    r"|(?<![\w@.-])(?P<labels>(?:[\w-]+\.)+)(?P<ending>[a-z]{2,24})\b(?P<path>/[^\s)>\]]*)?", re.IGNORECASE)
OFFICIAL_SITES = ("gov.in", "rbi.org.in", "mudra.org.in")  # As on the chat page. Nobody else can get a name under these
MARKDOWN_LINK = re.compile(r"\[([^\[\]]*)\]\(([^()]*)\)")
TAKEN_OUT = "It had a link, phone number or address in it that isn't from an official document or site. That was taken out."


def contacts_in(text: str):
    for match in CONTACTS.finditer(text):
        ending = match["ending"]
        if ending:
            # In "within 7 days.The" and "Pvt.Ltd" there is only a space missing, and DOR.No.BP.BC/4 is a circular
            usual = ending.lower() in ENDINGS and (ending.islower() or ending.isupper())
            if not (usual or match["path"] and ending.islower()) or not re.search(r"[^\W\d_]", match["labels"]):
                continue
        yield match


def same_for_all(contact: str) -> str:
    """Two ways to write one number, or two pages of one website, come out the same"""
    contact = contact.lower().strip(".,;:!?'\"*")
    if re.fullmatch(r"[+\d\s.-]+", contact):
        digits = re.sub(r"\D", "", contact)
        return digits.removeprefix("91") if len(digits) == 12 else digits
    if "@" in contact and "/" not in contact:
        return contact
    # A browser goes to b.com for https://a.com@b.com
    site = re.split(r"[/?#\\]", re.sub(r"^(?:[a-z][a-z0-9+.-]*:)?//", "", contact))[0].rsplit("@", 1)[-1]
    return site.split(":")[0].removeprefix("www.")


def without_unknown_contacts(answer: str, sources: list) -> tuple:
    """
    The answer without links, phone numbers and addresses, except those from an official document or to an official
    site, and how many that were. Of a Markdown link that leads anywhere else, only its words stay.
    """
    documents = {same_for_all(match[0]) for source in sources if source["metadata"].get("data_type") != "figures"
                 for match in contacts_in(tidy(source["text"]))}
    removed = 0

    def is_official(contact: str) -> bool:
        contact = same_for_all(contact)
        return contact in documents or bool(re.fullmatch(r"[a-z0-9.-]+", contact)) and any(
            f".{contact}".endswith(f".{site}") for site in OFFICIAL_SITES)

    def only_words(match):
        nonlocal removed
        if is_official(match[2]):
            return match[0]
        removed += 1
        return match[1]

    answer = MARKDOWN_LINK.sub(only_words, tidy(answer))
    pieces, end = [], 0
    for match in contacts_in(answer.translate(HINDI_DIGITS)):
        if not is_official(match[0]):
            contact = match[0].rstrip(".,;:!?'\"*")
            pieces += [answer[end:match.start()], "[removed]"]
            end = match.start() + len(contact)
            removed += 1
    return "".join([*pieces, answer[end:]]), removed
