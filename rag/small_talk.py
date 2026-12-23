"""
SMALL TALK: FIXED REPLIES WITHOUT GEMINI
========================================

"hi", "how are you" and "thanks" are not questions about a document. Before
this file, each of them cost up to three Gemini calls (complete the follow-up,
choose the route, write the answer), and the answer was "I couldn't find the
answer in the provided documents".

small_talk(message) returns a fixed reply, or None for everything else. The
rule is strict on purpose: the WHOLE message must be small talk.

    "Hii, how are u?"                     -> a reply
    "Hi, how many moons does Mars have?"  -> None: a real question

A wrong None costs a few calls. A wrong reply would hide the user's real
question, so when in doubt the message goes to Gemini.
"""

import re

# Kind of small talk -> (its phrases, the reply). A message can have several
# kinds ("hi, thanks!"): the FIRST kind in this list that is found gives the reply.
SMALL_TALK = {
    "help": (["who are you", "what are you", "what is your name", "whats your name", "what can you do",
              "what do you do", "how do you work", "how does this work", "help", "help me"],
             "I am DocTalkie. I answer questions about your documents and show the sources I used. You can ask "
             "for a fact, compare numbers in a table, or write \"Summarize\" and a file name."),
    "how": (["how are you", "how are you doing", "how is it going", "hows it going", "how do you do", "whats up",
             "what is up", "sup", "wassup", "how was your day", "kaise ho", "kaise ho aap", "aap kaise ho"],
            "I'm ready to help! What would you like to know about your documents?"),
    "bye": (["bye", "bye bye", "goodbye", "good bye", "see you", "see you later", "good night"],
            "Goodbye! Your documents stay here for the next time."),
    "thanks": (["thanks", "thank you", "thankyou", "thx", "ty", "tysm", "many thanks", "dhanyavad", "shukriya"],
               "You're welcome! Ask me if you want to know more about your documents."),
    "hi": (["hi", "hey", "hello", "helo", "hola", "yo", "hii", "heyy", "greetings", "good morning",
            "good afternoon", "good evening", "namaste", "namaskar"],
           "Hello! Ask me a question about your documents."),
    "ok": (["ok", "okay", "cool", "nice", "great", "awesome", "perfect", "good", "very good", "got it", "i see",
            "good job", "well done", "lol", "haha"],
           "Good! Ask me another question about your documents when you are ready."),
}
# Words that may stand around the phrases, but are not small talk alone.
FILLERS = ["there", "doctalkie", "friend", "bro", "sir", "madam", "buddy", "dear", "everyone", "all", "again",
           "today", "so much", "very much", "a lot", "and", "so", "please", "now", "for your help", "for the help"]
SHORT_FORMS = {"u": "you", "ur": "your", "r": "are", "im": "i am"}
MAX_WORDS = 12

_kind_of = {phrase: kind for kind, (phrases, _) in SMALL_TALK.items() for phrase in phrases}
_longest = max(len(p.split()) for p in [*_kind_of, *FILLERS])


def words_of(message):
    """'Hiiii, how r u?? 😊' -> ['hii', 'how', 'are', 'you']"""
    text = re.sub(r"['’`]", "", message.lower())          # "what's" -> "whats"
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)            # "hiiii" -> "hii"
    words = re.findall(r"\w+", text)                      # drops punctuation and emoji
    return [SHORT_FORMS.get(w, w) for w in words]


def small_talk(message):
    """A fixed reply if the whole message is small talk, else None."""
    words = words_of(message)
    if not words or len(words) > MAX_WORDS:
        return None
    # "helloo", "okk": a double last letter that is no phrase by itself
    words = [w[:-1] if len(w) > 2 and w[-1] == w[-2] and w not in _kind_of and w[:-1] in _kind_of else w
             for w in words]
    kinds, i = set(), 0
    while i < len(words):                                 # cut the message into known phrases, longest first
        for n in range(min(_longest, len(words) - i), 0, -1):
            phrase = " ".join(words[i:i + n])
            if phrase in _kind_of or phrase in FILLERS:
                break
        else:
            return None                                   # a word that is not small talk: a real question
        if phrase in _kind_of:
            kinds.add(_kind_of[phrase])
        i += n
    return next((reply for kind, (_, reply) in SMALL_TALK.items() if kind in kinds), None)


if __name__ == "__main__":
    # Try it:  python -m rag.small_talk "hii how are u"
    import sys
    text = " ".join(sys.argv[1:]) or "hi"
    print(small_talk(text) or "(not small talk: this goes to Gemini)")
