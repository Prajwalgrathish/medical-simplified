# %%
from dotenv import load_dotenv
from pathlib import Path
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from chromadb import Client

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PDF = PROJECT_ROOT / "medical_report.pdf"

# LLM 1: Medical report simplification
llm = ChatOpenAI(
    model="gemma-4-26b-a4b-it",
    temperature=0.5,
    api_key=os.getenv("FREELLMAPI_API_KEY"),
    base_url=os.getenv("FREELLMAPI_BASE_URL", "http://127.0.0.1:31415/v1")
)

# LLM 2: RAG chatbot
google_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# %%
from reportlab.platypus import SimpleDocTemplate, Paragraph  # pyrefly: ignore
from reportlab.lib.styles import getSampleStyleSheet # pyrefly: ignore

# %%
def remove_personal_info(text: str, keep_age: bool = False, known_names=None) -> str:
    """
    De-identify medical-report text. Removes: EMAIL, ID, DOB, PHONE, AGE, NAME, ADDRESS.
    Everything (patterns + helpers) lives inside this one function.
      keep_age=True      -> leave ages untouched
      known_names=[...]  -> extra names (e.g. from upload form) scrubbed everywhere in the text
    """
    import re
    import unicodedata

    EMAIL, ID, DOB, PHONE, AGE, NAME, ADDRESS = (
        "[EMAIL]", "[ID]", "[DOB]", "[PHONE]", "[AGE]", "[NAME]", "[ADDRESS]",
    )

    # --------------------------------------------------------------------------
    # helpers
    # --------------------------------------------------------------------------
    _FLAGS = re.I | re.M


    def _normalise(t: str) -> str:
        t = re.sub(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]", "", t)           # zero-width
        t = re.sub(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]", " ", t)  # odd spaces
        t = t.replace("\uff1a", ":").replace("\ufe55", ":").replace("\u2236", ":")
        t = t.replace("\r\n", "\n").replace("\r", "\n")
        # non-ASCII decimal digits (Devanagari, Arabic-Indic, full-width) -> ASCII
        return "".join(
            str(unicodedata.digit(c)) if (c.isdecimal() and not c.isascii()) else c
            for c in t
        )


    def _w(word: str) -> str:
        e = re.escape(word.replace("'", "QQQQ")).replace(r"\.", r"\.?")
        return e.replace("QQQQ", "['’]?")


    def _lbl(*labels: str) -> str:
        """Build a label alternation. Spaces inside a label may be missing/odd
        (PDF extraction: 'PatientName', 'Patient  Name'); dots are optional."""
        alts = []
        for l in sorted(labels, key=len, reverse=True):
            alts.append(r"\.?[ \t]*".join(_w(p) for p in l.split(" ")) + r"\.?")
        return "(?:" + "|".join(alts) + ")"


    _SEP_REQ = r"[ \t]*[:=\-–—][ \t]*"            # separator mandatory
    _SEP_OPT = r"[ \t]*[:=\-–—#]*[ \t]*"          # separator optional (value is self-validating)
    _PRE = r"(?<![A-Za-z0-9])"

    # words that mark "the next field starts here" on single-line PDF text
    _STOP = (
        r"age|sex|gender|dob|d\.o\.b|date|id|uhid|mrn|phone|mobile|mob|tel|contact|"
        r"ref|referred|collected|reported|registered|received|sample|specimen|lab|"
        r"report|patient|address|email|e-mail|pin|zip|visit|bill|bed|ward|time|"
        r"barcode|sid|status|test|investigation"
    )


    def _sub_label(text, labels, value, ph, sep=_SEP_REQ, pre="", tail=""):
        pat = re.compile(
            r"%s%s(%s%s)(?:%s)%s" % (pre, _PRE, _lbl(*labels), sep, value, tail), _FLAGS
        )
        return pat.sub(lambda m: m.group(1) + ph, text)


    # --------------------------------------------------------------------------
    # 1. EMAIL
    # --------------------------------------------------------------------------
    _EMAIL_RE = re.compile(
        r"(?:mailto:)?[\w.%+\-']+@[\w\-]+(?:\.[\w\-]+)+"                       # normal
        r"|[\w.%+\-]+[ \t]*[\[(\{][ \t]*at[ \t]*[\])\}][ \t]*[\w\-]+"          # x [at] y [dot] com
        r"(?:[ \t]*[\[(\{][ \t]*dot[ \t]*[\])\}][ \t]*[\w\-]+)+",
        re.I,
    )


    def _emails(t):
        return _EMAIL_RE.sub(EMAIL, t)


    # --------------------------------------------------------------------------
    # 2. IDs
    # --------------------------------------------------------------------------
    _ID_LABELS = [
        "id", "patient id", "pid", "patient no", "patient number", "patient #",
        "uhid", "mrn", "medical record number", "medical record no", "record no",
        "record number", "record #", "reg no", "reg number", "reg id",
        "registration no", "registration number", "registration id",
        "report id", "report no", "report number", "lab id", "lab no",
        "lab number", "sample id", "sample no", "sample number", "specimen id",
        "specimen no", "accession no", "accession number", "accession id",
        "barcode", "bar code", "sid", "visit id", "visit no", "visit number",
        "op no", "opd no", "opd number", "ip no", "ipd no", "ip number",
        "encounter id", "encounter no", "case no", "case number", "case id",
        "bill no", "bill number", "invoice no", "invoice number", "ref no",
        "ref id", "reference no", "reference number", "reference id", "order id",
        "order no", "order number", "requisition no", "requisition id",
        "episode no", "episode id", "file no", "file number", "card no",
        "token no", "uid", "aadhaar", "aadhaar no", "aadhaar number", "aadhar",
        "aadhar no", "aadhar number", "abha", "abha id", "abha number", "pan",
        "pan no", "pan number", "passport", "passport no", "passport number",
        "ssn", "social security number", "social security no", "nhs number",
        "driving licence", "driving license", "dl no", "voter id",
        "insurance id", "insurance no", "policy no", "policy number",
        "member id", "membership no", "claim no", "claim id", "tpa id",
        "admission no", "admission number", "ip id", "client id", "client code",
        "customer id", "patient code", "pat id",
    ]
    # token must contain >=1 digit, 3+ chars, no trailing punctuation
    _ID_VAL = (
        r"(?=[A-Za-z0-9#/\-_.]*\d)[A-Za-z0-9#](?:[A-Za-z0-9#/\-_.]*[A-Za-z0-9#])"
    )
    _ID_FREE = re.compile(
        r"(?<!\d)\d{4}[ \-]\d{4}[ \-]\d{4}(?!\d)"          # Aadhaar 1234 5678 9012
        r"|(?<!\d)[2-9]\d{11}(?!\d)"                         # Aadhaar contiguous
        r"|\b\d{3}-\d{2}-\d{4}\b"                            # US SSN
        r"|\b[A-Z]{5}\d{4}[A-Z]\b"                           # PAN
        r"|\b[A-PR-WY][1-9]\d{6}\b"                          # Indian passport
    )


    def _ids(t):
        t = _ID_FREE.sub(ID, t)
        return _sub_label(t, _ID_LABELS, _ID_VAL, ID, sep=_SEP_OPT)


    # --------------------------------------------------------------------------
    # 3. DOB
    # --------------------------------------------------------------------------
    _MON = (
        r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
        r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    )
    _DATE = "|".join([
        r"\d{1,4}[ \t]*[/\-.][ \t]*\d{1,2}[ \t]*[/\-.][ \t]*\d{1,4}",           # 12/05/1990, 1990-05-12
        r"\d{1,2}(?:st|nd|rd|th)?[ \t\-/.,]*(?:of[ \t]+)?" + _MON + r"\.?[ \t\-/.,]*\d{2,4}",  # 12th May, 1990
        _MON + r"\.?[ \t\-/.]*\d{1,2}(?:st|nd|rd|th)?,?[ \t\-/.]*\d{2,4}",      # May 12, 1990
        _MON + r"\.?,?[ \t]*\d{4}",                                              # May 1990
        r"\d{1,2}[ \t]+\d{1,2}[ \t]+\d{4}",                                      # 12 05 1990
        r"\d{8}",                                                                # 12051990
        r"\d{4}",                                                                # year only
    ])
    _DOB_LABELS = [
        "dob", "d.o.b", "date of birth", "birth date", "birthdate", "birthday",
        "born", "born on", "year of birth", "yob", "dob/age", "date of birth/age",
        "dob / age", "date of birth / age",
    ]
    _DOB_PAREN = r"(?:[ \t]*\([^)\n]*\))?"
    _DOB_SEP = _DOB_PAREN + r"[ \t]*(?:[:=\-–—]|\bon\b)?[ \t]*"
    _AGE_IN_PAREN = (
        r"(?:[ \t]*[(/,][ \t]*\d{1,3}[ \t]*(?:years?|yrs?|y)\b\.?[ \t]*\)?)?"
    )


    def _dob(t, keep_age):
        tail = "" if keep_age else _AGE_IN_PAREN
        return _sub_label(t, _DOB_LABELS, _DATE, DOB, sep=_DOB_SEP, tail=tail)


    # --------------------------------------------------------------------------
    # 4. PHONE
    # --------------------------------------------------------------------------
    _PHONE_LABELS = [
        "phone", "phone no", "phone number", "tel", "tel no", "telephone",
        "telephone no", "mobile", "mobile no", "mobile number", "mob", "mob no",
        "cell", "cell no", "cell phone", "contact", "contact no", "contact number",
        "contact details", "ph", "ph no", "whatsapp", "whatsapp no", "fax",
        "fax no", "alternate no", "alternate number", "alt no", "alt contact",
        "alternate contact", "emergency contact", "emergency no", "helpline",
    ]
    _PHONE_VAL = r"(?:\+|\()?\d[\d \t().\-/,]{5,}\d"
    _PHONE_FREE = re.compile("|".join([
        # Indian mobile, optional +91 / 91 / 0091 / 0
        r"(?<![\d.])(?:(?:\+|00)?91[ \t.\-]?|0)?[6-9]\d{4}[ \t.\-]?\d{5}(?!\d)",
        # Indian landline with STD code: 080-23456789, 011 2345 6789
        r"(?<![\d.])0\d{2,4}[ \t.\-)]+\d{3,4}[ \t.\-]?\d{3,4}(?!\d)",
        # (080) 2345 6789
        r"\(\s*0?\d{2,5}\s*\)[ \t.\-]?\d{3,5}[ \t.\-]?\d{3,5}(?!\d)",
        # US/CA
        r"(?<![\d.])(?:\+?1[ \t.\-]?)?\(?\d{3}\)?[ \t.\-]\d{3}[ \t.\-]\d{4}(?!\d)",
        # any international +CC ...
        r"\+\d{1,3}[ \t.\-]?\(?\d{1,4}\)?(?:[ \t.\-]?\d{2,5}){2,4}(?!\d)",
        # toll free
        r"(?<![\d.])1[ \t\-]?8(?:00|88|77|66)[ \t\-]?\d{2,3}[ \t\-]?\d{3,4}(?!\d)",
    ]))


    def _phones(t):
        t = _sub_label(t, _PHONE_LABELS, _PHONE_VAL, PHONE, sep=_SEP_OPT)
        return _PHONE_FREE.sub(PHONE, t)


    # --------------------------------------------------------------------------
    # 5. AGE
    # --------------------------------------------------------------------------
    _YU = r"(?i:years?|yrs?|yr|y)"
    _MU = r"(?:months?|mths?|mos?|weeks?|wks?|days?)"
    _AGE_VAL = (
        r"\d{1,3}(?:\.\d+)?(?:[ \t]*%s\b\.?)?"
        r"(?:[ \t,]*(?:and[ \t]+)?\d{1,2}[ \t]*(?:%s|m|d)\b)*(?:[ \t]*old\b)?" % (_YU, _MU)
    )
    _AGE_LABELS = [
        "age", "aged", "age of", "patient age", "age in years", "age (years)",
        "age/sex", "age / sex", "age/gender", "age / gender", "age & sex",
        "age and sex", "age-sex", "age/sex/dob",
    ]
    _SEXAGE_LABELS = ["sex/age", "sex / age", "gender/age", "gender / age", "sex-age"]
    _SEXAGE_VAL = r"(?:[A-Za-z]{1,6}[ \t]*[/,\-][ \t]*)?" + _AGE_VAL
    _SEXTOK = r"(?:[MF]\b(?!/)|(?i:male|female)\b)"


    def _age(t):
        t = _sub_label(t, _AGE_LABELS, _AGE_VAL, AGE, sep=r"[ \t]*[:=\-–—]*[ \t]*")
        t = _sub_label(t, _SEXAGE_LABELS, _SEXAGE_VAL, AGE, sep=r"[ \t]*[:=\-–—]*[ \t]*")
        # "45-year-old", "45 yr old", "3-month-old", "10 days old"
        t = re.sub(
            r"(?<![\w.])\d{1,3}(?:\.\d+)?[ \t]*-?[ \t]*(?:%s|%s)[ \t]*-?[ \t]*old\b"
            % (_YU.replace("|y)", ")"), _MU), AGE, t, flags=re.I)
        # "45 y/o", "45yo", "45 y.o."
        t = re.sub(r"(?<![\w.])\d{1,3}[ \t]*-?[ \t]*(?:y[ \t]*/[ \t]*o|y\.[ \t]?o\.?|yo)(?![A-Za-z])",
                   AGE, t, flags=re.I)
        # "45Y/M", "45 yrs / Female", "45/M"
        t = re.sub(
            r"(?<![\w./])\d{1,3}(?:[ \t]*%s)?(?=[ \t]*/[ \t]*%s)" % (_YU, _SEXTOK),
            AGE, t)
        t = re.sub(
            r"(?<![\w./])\d{1,3}(?:[ \t]*%s)?(?=[ \t]*/[ \t]*(?i:male|female)\b)" % _YU,
            AGE, t, flags=re.I)
        # "M/45", "Female / 45 Y"
        t = re.sub(
            r"(\b(?:M|F|(?i:male|female))[ \t]*/[ \t]*)\d{1,3}(?:[ \t]*%s\b)?(?![\d/])" % _YU,
            lambda m: m.group(1) + AGE, t)
        # "45 years Male", "45 Y F"
        t = re.sub(
            r"(?<![\w.])\d{1,3}[ \t]*(?:years?|yrs?)(?=[ \t,]*%s)" % _SEXTOK, AGE, t)
        return t


    # --------------------------------------------------------------------------
    # 6. NAMES
    # --------------------------------------------------------------------------
    _L = r"[^\W\d_]"
    _TOK = r"%s(?:%s|['’\-.])*" % (_L, _L)
    _NAME_VAL = r"(?!(?:%s)\b)%s(?:,?[ \t]+(?!(?:%s)\b)%s){0,5}" % (_STOP, _TOK, _STOP, _TOK)

    _NAME_STRONG = [
        "patient name", "name of patient", "name of the patient", "patient's name",
        "full name", "first name", "middle name", "last name", "surname",
        "given name", "family name", "customer name", "client name",
        "prepared for", "guardian name", "guardian", "parent name",
        "parent/guardian", "father name", "father's name", "mother name",
        "mother's name", "spouse name", "husband name", "wife name",
        "next of kin", "emergency contact name", "relative name",
        "attendant name", "informant", "referred by", "referring doctor",
        "referring physician", "ref by", "ref doctor", "ref dr", "referred doctor",
        "consulting doctor", "consultant", "treating doctor",
        "attending physician", "physician", "pathologist", "radiologist",
        "doctor name", "doctor", "dr name", "technician", "technologist",
        "collected by", "reported by", "verified by", "authorised by",
        "authorized by", "approved by", "signed by", "validated by", "entered by",
        "prepared by", "checked by", "performed by", "requested by", "ordered by",
        "sample collected by", "phlebotomist", "nurse", "surgeon",
        "emergency contact", "relation name", "mr/ms", "name of doctor",
    ]
    _NOT_TEST = "".join(
        "(?<!%s )" % w for w in
        ["test", "drug", "medicine", "medication", "lab", "laboratory", "hospital",
         "generic", "brand", "panel", "parameter", "method", "company", "clinic",
         "file", "sample", "specimen", "package", "profile", "investigation",
         "analyte", "organism", "item", "product", "centre", "center", "branch",
         "facility", "service", "doc", "ward"]
    )
    _TITLES = ["Mr", "Mrs", "Ms", "Miss", "Mx", "Dr", "Prof", "Shri", "Shree", "Smt",
               "Sri", "Kumari", "Baby", "Master"]
    _TITLE_ALT = "|".join(sorted({x for t in _TITLES for x in (t, t.upper())},
                                 key=len, reverse=True))
    _NW = r"[A-Z][A-Za-z'’\-]*\.?"
    _NAME_CAP = r"%s(?:[ \t]+(?!(?i:%s)\b)%s){0,3}" % (_NW, _STOP, _NW)


    def _names(t, known_names):
        # a) strong labels (value may sit on the next line)
        t = _sub_label(t, _NAME_STRONG, _NAME_VAL, NAME)
        t = re.sub(
            r"%s(%s%s)[ \t]*\n[ \t]*(?:%s)" % (_PRE, _lbl("patient name", "name of patient", "name"),
                                               _SEP_REQ.replace("[ \t]*$", ""), _NAME_VAL),
            lambda m: m.group(1) + "\n" + NAME, t, flags=_FLAGS)
        # b) bare "Name:" (but not "Test Name:", "Drug Name:" ...)
        t = _sub_label(t, ["name"], _NAME_VAL, NAME, pre=_NOT_TEST)
        # c) "Patient: John Smith" / "Client: ..." (skip "Patient: male", "Patient: is ...")
        t = _sub_label(
            t, ["patient", "client", "pt"],
            r"(?!(?:male|female|is|are|has|have|was|were|with|presented|presents|complains|"
            r"denies|reports|came|the|an|a|no|not|in|on|at|age|aged|and|who|name)\b)" + _NAME_VAL,
            NAME)
        # d) "Dear John Smith"
        t = re.sub(r"(?m)\b(Dear[ \t]+(?:(?:%s)\.?[ \t]*)?)%s" % (_TITLE_ALT, _NAME_CAP),
                   lambda m: m.group(1) + NAME, t)
        # e) titles: Mr. Rahul Sharma / Dr. A. K. Rao / MRS. PRIYA  (not "Master Health Checkup")
        t = re.sub(
            r"\b(?!Master[ \t]+(?:Health|Check|Package|Panel|Profile)\b)(?:%s)(?![A-Za-z])\.?[ \t]*%s"
            % (_TITLE_ALT, _NAME_CAP), NAME, t)
        # f) relations: S/o Ramesh Kumar, W/o ..., Son of ..., Wife of Mr. X
        t = re.sub(r"\b(?:[SDCB]/[oO]|W/o)[ \t.:]+%s" % _NAME_CAP, NAME, t)
        t = re.sub(r"\b(?i:son|daughter|wife|husband|father|mother|brother|sister|spouse)[ \t]+of[ \t]+%s" % _NAME_CAP,
                   lambda m: m.group(0).split()[0] + " of " + NAME, t)
        # g) names we already know (from metadata / filename / form fields)
        for n in _expand_names(known_names):
            t = re.sub(r"(?<![A-Za-z])%s(?![A-Za-z])" % re.escape(n).replace(r"\ ", r"[ \t]+"),
                       NAME, t, flags=re.I)
        return t


    def _expand_names(known):
        out = set()
        for full in known or []:
            full = (full or "").strip()
            if not full:
                continue
            out.add(full)
            out.update(p for p in re.split(r"[\s,]+", full) if len(p) >= 3)
        return sorted(out, key=len, reverse=True)


    # --------------------------------------------------------------------------
    # 7. ADDRESS
    # --------------------------------------------------------------------------
    _ADDR_LABELS = [
        "address", "addr", "residential address", "permanent address",
        "current address", "present address", "correspondence address",
        "home address", "mailing address", "postal address", "billing address",
        "residence", "street address", "street", "city", "town", "village",
        "locality", "district", "taluk", "tehsil", "landmark", "address line",
        "address line 1", "address line 2", "address 1", "address 2",
        "resident of", "residing at", "city/state", "city / state",
    ]
    _ADDR_VAL = r"[^\n|\t]+?"
    _ADDR_END = (
        r"(?=[ \t]*\||\t|[ \t]+(?:%s)[ \t]*[:\-=]|[ \t]*$)" % _STOP
    )
    _ADDR_CONT = (
        r"(?:[ \t]*\n[ \t]*(?![^\n:]{0,40}[:=][ \t])(?=[^\n]*(?:,|\b\d{5,6}\b))[^\n]+){0,3}"
    )
    _US_STATES = (
        "AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|"
        "MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC"
    )
    _IN_STATES = (
        "Andhra Pradesh|Arunachal Pradesh|Assam|Bihar|Chhattisgarh|Goa|Gujarat|Haryana|"
        "Himachal Pradesh|Jharkhand|Karnataka|Kerala|Madhya Pradesh|Maharashtra|Manipur|"
        "Meghalaya|Mizoram|Nagaland|Odisha|Orissa|Punjab|Rajasthan|Sikkim|Tamil Nadu|"
        "Telangana|Tripura|Uttar Pradesh|Uttarakhand|West Bengal|Delhi|New Delhi|"
        "Chandigarh|Puducherry|Pondicherry|Jammu|Kashmir|Ladakh"
    )
    _STREET_WORDS = (
        "Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Boulevard|Blvd|Drive|Nagar|Colony|"
        "Layout|Cross|Main|Marg|Path|Circle|Court|Ct|Way|Place|Pl|Highway|Hwy|"
        "Sector|Phase|Block|Extension|Enclave|Apartments?|Residency|Towers?"
    )


    def _addresses(t):
        pat = re.compile(
            r"%s(%s%s)%s%s" % (_PRE, _lbl(*_ADDR_LABELS), _SEP_REQ, _ADDR_VAL + _ADDR_END, _ADDR_CONT),
            _FLAGS)
        t = pat.sub(lambda m: m.group(1) + ADDRESS, t)
        # "resident of X, Y" / "residing at X" (no colon)
        t = re.sub(r"(?i)\b((?:resident[ \t]+of|residing[ \t]+at)[ \t]+)[^\n]+", r"\1" + ADDRESS, t)
        # labelled PIN / ZIP / postcode
        t = re.sub(
            r"(?i)(\b(?:pin(?:[ \t]*code)?|zip(?:[ \t]*code)?|post(?:al)?[ \t]*code)[ \t]*[:\-#=]?[ \t]*)"
            r"(?:\d{3}[ \t]?\d{3}|\d{5}(?:-\d{4})?|[A-Z]\d[A-Z][ \t]?\d[A-Z]\d|"
            r"[A-Z]{1,2}\d[A-Z\d]?[ \t]?\d[A-Z]{2})\b",
            lambda m: m.group(1) + ADDRESS, t)
        # house / flat / plot ... (rest of the line)
        t = re.sub(
            r"(?i)\b(?:flat|house|h\.?[ \t]?no|door|plot|apt|apartment|villa|bldg|building)\b\.?"
            r"[ \t]*(?:no\.?|number|#)?[ \t]*[:\-]?[ \t]*\d[\w\-/]*[^\n|\t]*", ADDRESS, t)
        # "# 12, 3rd Cross, ..."
        t = re.sub(r"#[ \t]*\d+[A-Za-z]?(?:[-/]\d+)*[ \t]*,[^\n|\t]*", ADDRESS, t)
        # "123 Main Street", "12/A Gandhi Road", "221B Baker Street"
        t = re.sub(
            r"\b\d{1,5}[A-Za-z]?(?:[-/]\w+)*,?[ \t]+(?:[A-Z][\w.'’\-]*[ \t]+){0,4}"
            r"(?:%s)\b\.?(?:,?[ \t]+[A-Z][\w.'’\-]*){0,4}" % _STREET_WORDS, ADDRESS, t)
        # city + unlabelled PIN: "Bengaluru - 560001", "Pune, 411001", "Karnataka 560 001"
        t = re.sub(
            r"(?<=[A-Za-z])([ \t]*[,\-–][ \t]*)"
            r"[1-9]\d{2}[ \t]?\d{3}\b(?![ \t]*(?:/|%|cells|cumm|mm|per|x10|mg|g/))",
            lambda m: m.group(1) + ADDRESS, t)
        # "Karnataka 560001", "Delhi 110001" (Indian state/UT name + PIN)
        t = re.sub(r"\b(?:%s)[ \t]+[1-9]\d{2}[ \t]?\d{3}\b" % _IN_STATES, ADDRESS, t, flags=re.I)
        # US "CA 94105(-1234)", UK, Canada
        t = re.sub(r"\b(?:%s)[ \t]+\d{5}(?:-\d{4})?\b" % _US_STATES, ADDRESS, t)
        t = re.sub(r"\b[A-Z]\d[A-Z][ \t]?\d[A-Z]\d\b", ADDRESS, t)
        t = re.sub(r"\b[A-Z]{1,2}\d[A-Z\d]?[ \t]\d[A-Z]{2}\b", ADDRESS, t)
        # collapse "[ADDRESS], [ADDRESS]" runs
        t = re.sub(r"(?:\[ADDRESS\][ \t,\-]*){2,}", ADDRESS, t)
        return t


    if not text:
        return text
    t = _normalise(text)
    t = _emails(t)
    t = _dob(t, keep_age)
    t = _ids(t)
    t = _phones(t)
    if not keep_age:
        t = _age(t)
    t = _names(t, known_names)
    t = _addresses(t)
    return t


# ============================================================
# TESTS - delete from here down if you only want the function
# ============================================================
r = remove_personal_info

fails = 0


def leak(label, text, secrets, keep=(), **kw):
    """secrets must disappear; keep strings must survive."""
    global fails
    out = r(text, **kw)
    bad = [s for s in secrets if s.lower() in out.lower()]
    lost = [k for k in keep if k not in out]
    if bad or lost:
        fails += 1
        print(f"FAIL [{label}] leaked={bad} lost={lost}\n   in : {text!r}\n   out: {out!r}")


# ---------------- EMAIL ----------------
leak("email basic", "Email: john.doe+lab@gmail.com", ["john.doe", "gmail"])
leak("email upper", "MAIL JOHN_DOE@HOSPITAL.CO.IN now", ["JOHN_DOE", "HOSPITAL"])
leak("email obf", "write to john.doe [at] gmail [dot] com", ["john.doe", "gmail"])
leak("email mailto", "mailto:a.b@x.org", ["a.b@x.org"])
leak("email apostrophe", "o'brien@mail.com", ["brien@"])

# ---------------- IDs ----------------
for t, s in [
    ("Patient ID: P-12345", "12345"), ("UHID : UH/2023/00987", "00987"),
    ("MRN#445566", "445566"), ("Report ID - RPT-2024-0001", "0001"),
    ("Reg. No.: 99887766", "99887766"), ("Registration Number 1234AB", "1234AB"),
    ("Lab No: L-889", "889"), ("Sample ID: S123456", "S123456"),
    ("Accession No: ACC.2024.77", "ACC.2024"), ("PatientID: 5551234", "5551234"),
    ("Aadhaar: 1234 5678 9012", "5678"), ("1234 5678 9012", "5678"),
    ("SSN 123-45-6789", "6789"), ("PAN: ABCDE1234F", "ABCDE"),
    ("Passport No: K1234567", "1234567"), ("Visit ID: V-2024-889", "889"),
    ("Bill No. 7788", "7788"), ("Policy No: POL/22/9981", "9981"),
    ("Record No: 0045", "0045"),
]:
    leak("id " + t, t, [s])
leak("id no digit label kept", "Patient ID: P-1.", ["P-1"], keep=["Patient ID"])

# ---------------- DOB ----------------
for t, s in [
    ("DOB: 12/05/1990", "1990"), ("D.O.B. 12-05-1990", "1990"),
    ("Date of Birth: 12 May 1990", "1990"), ("Date of Birth: May 12, 1990", "1990"),
    ("Birth Date : 12th May, 1990", "1990"), ("Birthday: 1990-05-12", "1990"),
    ("DOB (dd/mm/yyyy): 12/05/1990", "1990"), ("DOB: 12.05.90", "05.90"),
    ("Born on 12 Jan 1985", "1985"), ("Year of birth: 1985", "1985"),
    ("DOB: 12 / 05 / 1990", "1990"), ("DOB: 12-May-1990", "1990"),
    ("DOB: 12051990", "12051990"), ("Date of Birth: 12 05 1990", "1990"),
    ("DOB: 12/05/1990 (34 Y)", "34"),
]:
    leak("dob " + t, t, [s])

# ---------------- PHONE ----------------
for t, s in [
    ("Phone: +91 98765 43210", "98765"), ("Mobile: 9876543210", "9876543210"),
    ("9876543210", "9876543210"), ("+91-9876543210", "9876543210"),
    ("098765 43210", "43210"), ("Tel: 080-23456789", "23456789"),
    ("Ph: (080) 2345 6789", "2345"), ("Contact No: 080 2345 6789", "6789"),
    ("+1 (555) 123-4567", "4567"), ("555-123-4567", "4567"),
    ("555.123.4567", "4567"), ("+44 20 7946 0958", "0958"),
    ("Cell: 555 123 4567", "4567"), ("Call 1800-123-4567", "4567"),
    ("WhatsApp: +91 98765-43210", "43210"), ("Fax: 011-2345678", "2345678"),
    ("Mob 98765 43210 / 98450 12345", "12345"), ("0091 9876543210", "9876543210"),
]:
    leak("phone " + t, t, [s])

# ---------------- AGE ----------------
for t, s in [
    ("Age: 34", "34"), ("Age : 34 Years", "34"), ("AGE 34Y", "34"),
    ("Age/Sex: 34 Y / Male", "34"), ("Age/Gender: 34/M", "34"),
    ("Sex/Age: M/34", "34"), ("Patient is a 34-year-old male", "34"),
    ("34 year old woman", "34"), ("34 yo F", "34"), ("34 y/o", "34"),
    ("34Y/M", "34"), ("34 Yrs / Female", "34"), ("34/F", "34"),
    ("Age: 3 months 5 days", "3 months"), ("a 6-month-old infant", "6"),
    ("aged 70", "70"), ("Age: 34.5 yrs", "34"), ("M/34Y", "34"),
    ("34 years Male", "34"), ("Age: 2Y 3M 4D", "2Y"),
]:
    leak("age " + t, t, [s])
leak("keep_age", "Age: 34 Y, Sex: Male", [], keep=["34"], keep_age=True)

# ---------------- NAMES ----------------
for t, s in [
    ("Patient Name: Rahul Sharma", "Rahul"), ("Name: RAHUL KUMAR SHARMA", "RAHUL"),
    ("PATIENT NAME : mr. rahul sharma", "rahul"), ("Name - Priya Nair", "Priya"),
    ("Name: Rahul Sharma Age: 34", "Rahul"), ("Name: Sharma, Rahul", "Rahul"),
    ("Patient Name:\nRahul Sharma\nAge: 34", "Rahul"),
    ("Referred By: Dr. Anil Kumar MD", "Anil"), ("Doctor Name: Dr. S. Rao", "Rao"),
    ("Prepared for: Priya Nair", "Priya"), ("Consultant: Dr Meera Iyer", "Meera"),
    ("Collected By: Suresh", "Suresh"), ("Mr. Rahul Sharma was admitted", "Rahul"),
    ("Mrs. Priya Nair is stable", "Priya"), ("DR. ANIL KUMAR", "ANIL"),
    ("Dr.Anil Kumar", "Anil"), ("Ms Kavya Rao reported", "Kavya"),
    ("Father's Name: Ramesh Sharma", "Ramesh"), ("S/o Ramesh Sharma", "Ramesh"),
    ("W/o Sunita Devi", "Sunita"), ("Wife of Mr. Ramesh Sharma", "Ramesh"),
    ("Dear Mr. Sharma,", "Sharma"), ("Patient: Rahul Sharma", "Rahul"),
    ("Pathologist: Dr. Vikram Singh, MD", "Vikram"),
    ("Name: Rahul Sharma | Sex: M", "Rahul"), ("PatientName: Amit Shah", "Amit"),
    ("Emergency Contact: Sunita (Wife) 9876543210", "Sunita"),
    ("Name: José Müller-Ñandú", "Müller"),
]:
    leak("name " + t, t, [s])
leak("known_names", "Rahul's HbA1c is high. SHARMA R reviewed", ["Rahul", "SHARMA"],
     known_names=["Rahul Sharma"])
leak("name keeps tests", "Test Name   Result\nTest Name: Hemoglobin\nDrug Name: Metformin",
     [], keep=["Hemoglobin", "Metformin"])
leak("name keeps w/o", "Patient presented w/o fever. r/o MI. W/O cough",
     [], keep=["w/o fever", "r/o MI", "W/O cough"])
leak("name keeps Master Health", "Master Health Checkup done", [], keep=["Master Health Checkup"])
leak("name keeps ms unit", "QRS 90 ms Normal sinus", [], keep=["ms Normal"])
leak("patient: male", "Patient: male, hypertensive", [], keep=["male", "hypertensive"])
leak("name label stays", "Patient Name: Rahul Sharma", ["Rahul"], keep=["Patient Name", "[NAME]"])

# ---------------- ADDRESS ----------------
for t, s in [
    ("Address: 12, MG Road, Bengaluru 560001", "MG Road"),
    ("Address : Flat 4B, Sunrise Apts, Pune", "Sunrise"),
    ("Residence: 221B Baker Street, London", "Baker"),
    ("Address: 12 MG Road\nBengaluru, Karnataka 560001\nPhone: x", "Bengaluru"),
    ("PIN: 560001", "560001"), ("Pincode 560 001", "560 001"),
    ("ZIP Code: 94105-1234", "94105"), ("Zip: 94105", "94105"),
    ("# 12, 3rd Cross, Indiranagar, Bangalore", "Indiranagar"),
    ("123 Main Street, Springfield", "Main Street"),
    ("H.No 12-3-45, Banjara Hills", "Banjara"),
    ("Flat No. 301, Green Valley", "Green Valley"),
    ("Plot 45 Sector 12 Noida", "Sector"),
    ("Bengaluru - 560001", "560001"), ("Pune, 411001", "411001"),
    ("San Francisco, CA 94105", "94105"), ("Postal Code: M5V 2T6", "2T6"),
    ("SW1A 1AA", "1AA"), ("Mysuru, Karnataka 570001", "570001"), ("City: Mumbai", "Mumbai"),
    ("Address: 5 Park Lane Phone: 9876543210", "Park Lane"),
    ("Resident of 12 Gandhi Road, Mysuru", "Gandhi"),
    ("Street: Gandhi Road", "Gandhi"),
]:
    leak("addr " + t, t, [s])
leak("addr keeps lab", "Platelet count 250000 /cumm\nLocation: left lower lobe\nHb 13.5 g/dL\nPlatelets /cumm 150000 - 410000",
     [], keep=["250000", "left lower lobe", "13.5", "150000 - 410000"])

# ---------------- full report ----------------
REPORT = """
MEDI LAB DIAGNOSTICS            Ph: 080-4000 1234
Patient Name: Mr. Rahul Sharma        Age/Sex: 34 Y / Male
UHID: UH-2024-00987     Report ID: RPT/778899      Reg. No.: 55667788
DOB: 12-May-1990    Mobile: +91 98765 43210    Email: rahul.sharma@gmail.com
Address: 12, MG Road, Indiranagar,
Bengaluru, Karnataka 560038
Referred By: Dr. Anil Kumar         Collected On: 12/12/2026
Test Name           Result   Unit    Reference Range
Hemoglobin          13.5     g/dL    13.0 - 17.0
Platelet Count      250000   /cumm   150000 - 410000
HbA1c               6.8      %       4.0 - 5.6
Patient has 5 years history of diabetes; w/o fever. r/o CKD.
"""
out = r(REPORT, known_names=["Rahul Sharma"])
for s in ["Rahul", "Sharma", "34", "00987", "778899", "55667788", "1990", "98765",
          "rahul.sharma", "MG Road", "Indiranagar", "560038", "Anil", "4000 1234"]:
    if s in out:
        fails += 1
        print("FAIL [report] leaked", s)
for k in ["13.5", "250000", "6.8", "5 years history", "w/o fever", "r/o CKD",
          "Test Name", "Hemoglobin", "12/12/2026", "150000 - 410000"]:
    if k not in out:
        fails += 1
        print("FAIL [report] lost", k)
if r(out) != out:
    fails += 1
    print("FAIL [idempotent]")

print("\nALL PASSED" if not fails else f"\n{fails} FAILURES")
print("\n--- sample output ---\n" + out)

# %%


# %% [markdown]
# initial_state = {
#     "prompt": "\n".join(all_5_pages),
#     "page_1": first_page_text,
#     "page_2": second_page_text,
#     "page_3": third_page_text,
#     "page_4": fourth_page_text,
#     "page_5": fifth_page_text
# }
# 
# result = prompt_graph.invoke(initial_state)

# %%

import pymupdf


def extract_medical_report(pdf_bytes: bytes) -> dict[str, str]:

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:

        print("Total pages:", len(doc))

        if len(doc) != 5:
            raise ValueError(
                f"Expected 5 pages, but received {len(doc)} pages."
            )

        first_page_text = doc[0].get_text()
        print(f'first_page_text: \n{first_page_text}')

        second_page_text = doc[1].get_text()
        print(f'second_page_text: \n{second_page_text}')

        third_page_text = doc[2].get_text()
        print(f'third_page_text: \n{third_page_text}')

        fourth_page_text = doc[3].get_text()
        print(f'fourth_page_text: \n{fourth_page_text}')

        fifth_page_text = doc[4].get_text()
        print(f'fifth_page_text: \n{fifth_page_text}')

    # Remove personal information
    first_page_text = remove_personal_info(first_page_text) # pyrefly: ignore[bad-argument-type]
    second_page_text = remove_personal_info(second_page_text) # pyrefly: ignore[bad-argument-type]
    third_page_text = remove_personal_info(third_page_text) # pyrefly: ignore[bad-argument-type]
    fourth_page_text = remove_personal_info(fourth_page_text) # pyrefly: ignore[bad-argument-type]
    fifth_page_text = remove_personal_info(fifth_page_text) # pyrefly: ignore[bad-argument-type]

    all_5_pages = (
        'first_page :' + first_page_text
        + '\n second_page :' + second_page_text
        + '\n third_page :' + third_page_text
        + '\n fourth_page :' + fourth_page_text
        + '\n fifth_page :' + fifth_page_text
    )

    print(all_5_pages)

    return {
        "first_page_text": first_page_text,
        "second_page_text": second_page_text,
        "third_page_text": third_page_text,
        "fourth_page_text": fourth_page_text,
        "fifth_page_text": fifth_page_text,
        "all_5_pages": all_5_pages
    }

# %%

# %% [markdown]
# # ***defining a node - function***

# %%
from pydantic import BaseModel,Field
class prompt_schema(BaseModel):
    prompt:str=Field(description='you should generate a prompt regarding my words')
    page_1:str=Field(description='this is page 1,you should generate the simplification terms only for the terms in this page')
    page_2:str=Field(description='this is page 1,you should generate the simplification terms only for the terms in this page')
    page_3:str=Field(description='this is page 1,you should generate the simplification terms only for the terms in this page')
    page_4:str=Field(description='this is page 1,you should generate the simplification terms only for the terms in this page')
    page_5:str=Field(description='this is page 1,you should generate the simplification terms only for the terms in this page')
    major_findings:str = Field(description="Major medical issues explicitly mentioned in the complete medical report. Include only findings stated in the report; do not infer or diagnose conditions."
)

# %%
from langchain_core.prompts import ChatPromptTemplate

def prompt_gen(state:prompt_schema) -> dict:
    data = state.model_dump()


    template = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert academic content analyst and technical educator.
    Your task is to analyse the given context and generate a prompt
    that identifies every topic and subtopic and asks an AI model
    to simplify and explain all of them in easy-to-understand language.
    """
        ),
        (
            "human",
            """Context:
    {prompt}

    Identify every topic and subtopic mentioned in the context.
    Generate a clear, structured prompt that includes all identified
    topics and subtopics and instructs an AI model to explain each
    one in simple language without skipping anything.

    Preserve the original technical terminology.

    Your task is ONLY to generate the simplification prompt.
    Do not explain or simplify the topics yourself."""
        )
    ])


    

    chain = template | llm
    response = chain.invoke({"prompt": data['prompt']})

    return {
        "prompt": response.content
    }
    

# %%
def paper_1(state: prompt_schema) -> dict:
    data = state.model_dump()
    template = ChatPromptTemplate.from_messages([
    ("system", """
Simplify the given medical paper in clear, simple language.
Cover its main topics, explain medical terms briefly,
preserve all values and reference ranges, and don't invent
or repeat information.
Return only the simplified content.
"""),

    ("human", """
    Common simplification instructions:
    {prompt}

    Paper 1 content:
    {paper}
    """)
])

    chain = template | llm

    response = chain.invoke({
        "prompt": data["prompt"],
        "paper": data["page_1"]
    })

    return {
        "page_1": response.content
    }

# %%
def paper_2(state: prompt_schema) -> dict:
    data = state.model_dump()
    template = ChatPromptTemplate.from_messages([
    ("system", """
Simplify the given medical paper in clear, simple language.
Cover its main topics, explain medical terms briefly,
preserve all values and reference ranges, and don't invent
or repeat information.
Return only the simplified content.
"""),

    ("human", """
    Common simplification instructions:
    {prompt}

    Paper 2 content:
    {paper}
    """)
])

    chain = template | llm

    response = chain.invoke({
        "prompt": data["prompt"],
        "paper": data["page_2"]
    })

    return {
        "page_2": response.content
    }

# %%
def paper_3(state: prompt_schema) -> dict:
    data = state.model_dump()
    template = ChatPromptTemplate.from_messages([
    ("system", """
Simplify the given medical paper in clear, simple language.
Cover its main topics, explain medical terms briefly,
preserve all values and reference ranges, and don't invent
or repeat information.
Return only the simplified content.
"""),

    ("human", """
    Common simplification instructions:
    {prompt}

    Paper 3 content:
    {paper}
    """)
])

    chain = template | llm

    response = chain.invoke({
        "prompt": data["prompt"],
        "paper": data["page_3"]
    })

    return {
        "page_3": response.content
    }

# %%
def paper_4(state: prompt_schema) -> dict:
    data = state.model_dump()
    template = ChatPromptTemplate.from_messages([
    ("system","""
Simplify the given medical paper in clear, simple language.
Cover its main topics, explain medical terms briefly,
preserve all values and reference ranges, and don't invent
or repeat information.
Return only the simplified content.
"""),

    ("human", """
    Common simplification instructions:
    {prompt}

    Paper 4 content:
    {paper}
    """)
    ])

    chain = template | llm

    response = chain.invoke({
        "prompt": data["prompt"],
        "paper": data["page_4"]
    })

    return {
        "page_4": response.content
    }

# %%
def paper_5(state: prompt_schema) -> dict:
    data = state.model_dump()
    template = ChatPromptTemplate.from_messages([
        ("system", """
Simplify the given medical paper in clear, simple language.
Cover its main topics, explain medical terms briefly,
preserve all values and reference ranges, and don't invent
or repeat information.
Return only the simplified content.
"""),

        ("human", """
        Common simplification instructions:
        {prompt}

        Paper 5 content:
        {paper}
        """)
    ])

    chain = template | llm

    response = chain.invoke({
        "prompt": data["prompt"],
        "paper": data["page_5"]
    })

    return {
        "page_5": response.content
    }

# %%

def major_issue(state: prompt_schema) -> dict:

    data = state.model_dump()

    all_5_pages = (
        'first_page :' + data["page_1"]
        + '\n second_page :' + data["page_2"]
        + '\n third_page :' + data["page_3"]
        + '\n fourth_page :' + data["page_4"]
        + '\n fifth_page :' + data["page_5"]
    )

    template = ChatPromptTemplate.from_messages([
        ("system", """
        Identify the major medical issues explicitly mentioned
        in the complete medical report.

        Do not predict, diagnose, or infer conditions from test results.
        Include only findings stated in the report.
        If none are mentioned, clearly say so.
        """),
        ("human", """
        Complete Medical Report:
        {all_5_pages}
        """)
    ])

    chain = template | llm

    response = chain.invoke({
        "all_5_pages": all_5_pages
    })

    return {
        "major_findings": response.content
    }


# %%
def final_node(state:prompt_schema) -> dict:
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer # pyrefly: ignore
    from reportlab.lib.styles import getSampleStyleSheet # pyrefly: ignore
    data = state.model_dump()
    complete_info = data['page_1'] + data['page_2'] + data['page_3'] + data['page_4'] + data['page_5'] + data['major_findings']
    def create_pdf(text, output_path="medical_report.pdf"):

        doc = SimpleDocTemplate(output_path)
        styles = getSampleStyleSheet()
        story = []

        for paragraph in text.split("\n"):
            if paragraph.strip():
                story.append(Paragraph(paragraph, styles["BodyText"]))
                story.append(Spacer(1, 8)) # pyrefly: ignore

        doc.build(story) # pyrefly: ignore
    create_pdf(complete_info, output_path=str(OUTPUT_PDF))
    return {}


# %% [markdown]
# ## ***State Graph***

# %%
from langgraph.graph import StateGraph,START,END
p_graph=StateGraph(prompt_schema)
p_graph.add_node('prompt_gen',prompt_gen)
p_graph.add_node('paper_1',paper_1)
p_graph.add_node('paper_2',paper_2)
p_graph.add_node('paper_3',paper_3)
p_graph.add_node('paper_4',paper_4)
p_graph.add_node('paper_5',paper_5)
p_graph.add_node('major_issue',major_issue)
p_graph.add_node('final_node',final_node)


p_graph.add_edge(START, "prompt_gen")
p_graph.add_edge("prompt_gen", "major_issue")
p_graph.add_edge("major_issue", "paper_1")
p_graph.add_edge("paper_1", "paper_2")
p_graph.add_edge("paper_2", "paper_3")
p_graph.add_edge("paper_3", "paper_4")
p_graph.add_edge("paper_4", "paper_5")
p_graph.add_edge("paper_5", "final_node")
p_graph.add_edge("final_node", END)




# %% [markdown]
# ## ***Compiling the Graph***

# %%
prompt_graph=p_graph.compile()


# %% [markdown]
# ## ***Run the Graph***

# %%

def run_medical_report(pdf_bytes: bytes):

    # Extract and de-identify the uploaded PDF
    report_data = extract_medical_report(pdf_bytes)

    # Prepare the LangGraph initial state
    initial_state = {
        "prompt": report_data["all_5_pages"],
        "page_1": report_data["first_page_text"],
        "page_2": report_data["second_page_text"],
        "page_3": report_data["third_page_text"],
        "page_4": report_data["fourth_page_text"],
        "page_5": report_data["fifth_page_text"],
        "major_findings": ""
    }

    # Execute LangGraph
    result = prompt_graph.invoke(initial_state)

    return result

def run_medical_rag(collection, embed_model, query_text: str):

    retrieved_chunk = retrieve_relevant_chunks(
        collection,
        embed_model,
        query_text
    )

    final_answer = generate_rag_answer(
        retrieved_chunk,
        query_text
    )

    return final_answer
    # %%


# %%


# %%






# %%
import re
import math
import difflib
import fitz  # PyMuPDF  (pip install pymupdf)


def pdf_to_7_chunks(pdf_path, n_chunks=7, section_context=True, return_report=False):
    """
    Read a PDF of ANY page count, remove genuinely repeated content, and return
    exactly `n_chunks` (7) strings, approximately equal in size, in original
    order, split at logical boundaries (headings / tables / findings together).

    Deduplication rules
      * exact repeats (same test, same value/unit/range/flag, repeated
        paragraphs, repeated headers/footers, page numbers) -> removed
      * same test/paragraph but DIFFERENT values/flags -> BOTH kept and tagged
        "[REVIEW: ...]" so a human can check the conflict
    section_context : prefix a chunk that starts mid-section with "[Section: ...]"
    return_report   : if True returns (chunks, report) where report lists every
                      removed repeat and every flagged conflict
    """

    # ---------------- small helpers ----------------
    def norm(s):
        return re.sub(r"\s+", " ", s.lower()).strip()

    def is_heading(t):
        t = t.strip()
        numbered = re.match(r"^\d+[\.\)]\s+\D", t)
        if "\n" in t or not 4 <= len(t) <= 80 or t.endswith((".", ",", ";")):
            return False
        if re.search(r"\d", t) and not numbered:
            return False
        return bool(t.isupper() or t.endswith(":") or t.startswith("#") or numbered)

    FLAGW = {"low", "high", "normal", "abnormal", "critical", "borderline", "elevated",
             "decreased", "increased", "positive", "negative", "reduced", "no", "not",
             "without", "never"}
    NUM = re.compile(r"^[<>≤≥]?\d+(?:[.,]\d+)?$")
    STOP = {"in", "on", "at", "the", "a", "an", "your", "you", "if", "as", "for",
            "to", "of", "by", "it", "this", "that", "with", "and", "or", "page"}

    def parse_record(line):
        """(name, rest, has_digit) for 'test | value | unit ...' or 'Test 13.5 g/dL ...' lines."""
        line = line.strip()
        if " | " in line:
            cells = [c.strip() for c in line.split(" | ")]
            rest = norm(" ".join(cells[1:]))
            return norm(cells[0]).strip(":-–— "), rest, bool(re.search(r"\d", rest))
        if is_heading(line) or len(line) > 140:
            return None
        toks = line.split()
        if not toks or not toks[0][0].isalpha() or toks[0].lower().strip(":") in STOP:
            return None
        for i, t in enumerate(toks):
            if i >= 1 and NUM.match(t.strip("():,")):
                name = norm(" ".join(toks[:i])).strip(":-–— ")
                if i > 6 or len(name) < 3:
                    return None
                words = [w for w in toks[i:] if re.fullmatch(r"[a-z]{4,}[.,;:]?", w)
                         and w.strip(".,;:") not in FLAGW]
                if len(words) >= 3:            # reads like a sentence, not a result line
                    return None
                return name, norm(" ".join(toks[i:])), True
        return None

    # ---------- 1. extract text + tables, page by page (empty pages skipped) ----------
    raw = []  # dicts: text, kind, page, y0, y1, ph
    with fitz.open(str(pdf_path)) as doc:
        n_pages = len(doc)
        for pno, page in enumerate(doc):
            page_items, table_rects = [], []
            try:  # find_tables needs PyMuPDF >= 1.23
                for tbl in page.find_tables().tables: # pyrefly: ignore
                    rows = []
                    for row in tbl.extract() or []:
                        cells = [re.sub(r"\s+", " ", c or "").strip() for c in row]
                        if any(cells):
                            rows.append(" | ".join(cells))  # test | result | unit | range | flag
                    if rows:
                        page_items.append((tbl.bbox[1], "\n".join(rows), "table", tbl.bbox[3]))
                        table_rects.append(fitz.Rect(tbl.bbox))
            except Exception:
                pass
            blocks = []
            for b in page.get_text("blocks", sort=True):
                x0, y0, x1, y1, text, _n, btype = b[:7]
                if btype != 0:
                    continue
                text = "\n".join(re.sub(r"[ \t]+", " ", l).strip()
                                 for l in text.splitlines() if l.strip())
                if not text:
                    continue
                r = fitz.Rect(x0, y0, x1, y1)
                if r.get_area() > 0 and any((r & t).get_area() > 0.5 * r.get_area()
                                            for t in table_rects):
                    continue  # already captured inside a table
                blocks.append((x0, y0, y1, text))
            # cells of a borderless table row (same visual line) -> one "a | b | c" row
            rows_ = []
            for x0, y0, y1, text in blocks:
                in_margin = y0 < 0.10 * page.rect.height or y1 > 0.90 * page.rect.height # pyrefly: ignore
                short = (len(text) < 60 and "\n" not in text and not is_heading(text)
                         and not in_margin)
                if rows_ and short and rows_[-1]["short"] and abs(y0 - rows_[-1]["y0"]) < 4:
                    rows_[-1]["cells"].append((x0, text))
                    rows_[-1]["y1"] = max(rows_[-1]["y1"], y1)
                else:
                    rows_.append(dict(cells=[(x0, text)], y0=y0, y1=y1, short=short))
            for r_ in rows_:
                page_items.append((r_["y0"], " | ".join(t for _, t in sorted(r_["cells"])),
                                   "text", r_["y1"]))
            page_items.sort(key=lambda x: x[0])
            raw += [dict(text=t, kind=k, page=pno, y0=y0, y1=y1, ph=page.rect.height)
                    for y0, t, k, y1 in page_items]

    if not raw:
        raise ValueError(f"No extractable text found in {pdf_path}")

    # ---------- 1b. deduplicate (genuine repeats only; conflicts are kept + flagged) ----------
    report = dict(removed=[], review=[])
    PAGENUM = re.compile(r"^(page\s*)?\d+\s*(of|/)\s*\d+$|^page\s*\d+$", re.I)
    atoms = []
    for it in raw:
        if it["kind"] == "text":               # drop pure page-number lines, even inside a block
            keep_lines = [l for l in it["text"].splitlines() if not PAGENUM.match(l.strip())]
            if len(keep_lines) != len(it["text"].splitlines()):
                report["removed"].append(dict(page=it["page"] + 1, text="page number",
                                              reason="page number"))
                if not keep_lines:
                    continue
                it = dict(it, text="\n".join(keep_lines))
        base = dict(page=it["page"], y0=it["y0"], y1=it["y1"], ph=it["ph"],
                    drop=False, heading=False, rec=False,
                    margin=it["y0"] < 0.10 * it["ph"] or it["y1"] > 0.90 * it["ph"])
        if it["kind"] == "table":
            for row in it["text"].splitlines():
                pr = parse_record(row) or ("", norm(row), bool(re.search(r"\d", row)))
                atoms.append(dict(base, flags=[], text=row, rec=True, name=pr[0], rest=pr[1], meas=pr[2]))
            continue
        lines = it["text"].splitlines()
        if len(lines) == 1 and " | " not in lines[0] and is_heading(lines[0]):
            atoms.append(dict(base, flags=[], text=it["text"], heading=True))
            continue
        parsed = [parse_record(l) for l in lines]
        if all(parsed):
            for l, pr in zip(lines, parsed):
                atoms.append(dict(base, flags=[], text=l, rec=True, name=pr[0], rest=pr[1], meas=pr[2]))  # pyrefly: ignore
        else:
            atoms.append(dict(base, flags=[], text=it["text"]))

    def drop(a, why):
        a["drop"] = True
        report["removed"].append(dict(page=a["page"] + 1, text=a["text"], reason=why))

    def flag(a, msg):
        if msg not in a["flags"]:
            a["flags"].append(msg)

    # (a) repeated running headers / footers: header -> keep first copy, footer -> keep last copy
    for a in atoms:
        a["mk"] = "" if a["rec"] else norm(a["text"])
    margin_pages, keep_at = {}, {}
    for idx, a in enumerate(atoms):
        if not a["rec"] and a["margin"]:
            margin_pages.setdefault(a["mk"], set()).add(a["page"])
            if a["y1"] > 0.90 * a["ph"]:
                keep_at[a["mk"]] = idx                 # footer: last copy wins
            else:
                keep_at.setdefault(a["mk"], idx)       # header: first copy wins
    for idx, a in enumerate(atoms):
        if a["rec"] or not a["margin"] or a["mk"] not in margin_pages:
            continue
        need = max(3, math.ceil(0.5 * n_pages)) if a["heading"] else 2
        if len(margin_pages[a["mk"]]) >= need:
            if keep_at[a["mk"]] != idx:
                drop(a, "repeated page header/footer")
            else:
                a["boiler"] = True             # kept copy: not "new content" for heading checks

    # (b) repeated findings / paragraphs / headings
    def sig(t):
        nums = tuple(sorted(re.findall(r"[<>≤≥]?\d+(?:[.,]\d+)?", t)))
        return nums, frozenset(re.findall(r"[a-z]+", t.lower())) & FLAGW

    exact_rec, rec_by_name, par_seen, par_exact, seen_heads = set(), {}, [], set(), set()
    for a in atoms:
        if a["drop"]:
            continue
        if a["heading"]:
            h = norm(a["text"]).strip(":# ")
            if h in seen_heads:
                a["tentative"] = True          # decided below, once we know what follows
            seen_heads.add(h)
        elif a["rec"]:
            key = (a["name"], a["rest"])
            if key in exact_rec:
                drop(a, "exact repeat")
                continue
            exact_rec.add(key)
            if a["meas"] and a["name"]:
                prev = rec_by_name.setdefault(a["name"], [])
                if prev:
                    flag(a, f"REVIEW: differs from another '{a['name']}' entry in this report")
                    for p in prev:
                        flag(p, f"REVIEW: differs from another '{a['name']}' entry in this report")
                prev.append(a)
        else:
            n = norm(a["text"])
            if len(n) < 30:
                continue                       # short labels / units are never deduplicated
            if n in par_exact:
                drop(a, "exact repeat")
                continue
            for pn, pa in par_seen:
                if abs(len(pn) - len(n)) > 0.3 * max(len(pn), len(n)):
                    continue
                sm = difflib.SequenceMatcher(None, pn, n, autojunk=False)
                if sm.real_quick_ratio() < 0.8 or sm.quick_ratio() < 0.8:
                    continue
                ratio = sm.ratio()
                if ratio < 0.8:
                    continue
                # same statement only if the wording is identical apart from numbers / flag words
                if (set(re.findall(r"[a-z]+", pn)) ^ set(re.findall(r"[a-z]+", n))) - FLAGW:
                    continue
                if sig(pa["text"]) == sig(a["text"]):
                    if ratio >= 0.9:
                        drop(a, "near-duplicate (same values)")
                        break
                else:
                    msg = "REVIEW: similar passage with different values elsewhere in this report"
                    flag(a, msg)
                    flag(pa, msg)
                    report["review"].append(dict(first=pa["text"], second=a["text"]))
                    break
            if not a["drop"]:
                par_exact.add(n)
                par_seen.append((n, a))

    for name, lst in rec_by_name.items():      # conflict summary for the report
        if len(lst) > 1:
            report["review"].append(dict(test=name, entries=[x["text"] for x in lst]))

    for i, a in enumerate(atoms):              # repeated heading: keep only if new content follows
        if a.get("tentative") and not a["drop"]:
            keep = False
            for b in atoms[i + 1:]:
                if b["drop"] or b.get("boiler"):
                    continue
                if b["heading"]:
                    break
                keep = True
                break
            if not keep:
                drop(a, "repeated heading with no new content")

    items, run = [], []                        # rebuild (text, kind) items, consecutive rows = one table
    for a in atoms:
        if a["drop"]:
            continue
        txt = a["text"] + "".join(f"  [{m}]" for m in a["flags"]) # pyrefly: ignore
        if a["rec"]:
            run.append(txt)
        else:
            if run:
                items.append(("\n".join(run), "table"))
                run = []
            items.append((txt, "text"))
    if run:
        items.append(("\n".join(run), "table"))

    # ---------- 2. group into logical units ----------
    units, cur, heading = [], None, ""
    for text, kind in items:
        short = kind == "text" and len(text) < 60
        if kind == "text" and is_heading(text):
            heading = text.strip("# ").strip()
            cur = dict(text=text, start=True, heading=heading, kind="text",
                       head_only=True, short=False)
            units.append(cur)
        elif cur and cur["head_only"]:            # heading stays with its first block
            cur.update(text=cur["text"] + "\n" + text, head_only=False, # pyrefly: ignore
                       kind=kind, short=short)
        elif cur and short and cur["kind"] == "text" and cur["short"]:
            cur["text"] += "\n" + text            # label/value rows stay together
        else:
            cur = dict(text=text, start=False, heading=heading, kind=kind,
                       head_only=False, short=short)
            units.append(cur)

    # ---------- 3. split oversized units / ensure at least n_chunks units ----------
    def split_in_two(u):
        text, lines = u["text"], u["text"].splitlines()
        if len(lines) > 1:
            acc, idx = 0, 1
            for i, l in enumerate(lines[:-1], 1):
                acc += len(l) + 1
                idx = i
                if acc >= len(text) / 2:
                    break
            a, b = "\n".join(lines[:idx]), "\n".join(lines[idx:])
        else:
            parts = re.split(r"(?<=[.!?])\s+", text)
            if len(parts) < 2:
                parts = text.split()
            if len(parts) < 2:
                raise ValueError("cannot split further")
            k = len(parts) // 2
            a, b = " ".join(parts[:k]), " ".join(parts[k:])
        return dict(u, text=a), dict(u, text=b, start=False)

    while True:
        target = sum(len(u["text"]) for u in units) / n_chunks
        big = max(range(len(units)), key=lambda i: len(units[i]["text"]))
        if len(units) >= n_chunks and len(units[big]["text"]) <= 1.6 * target:
            break
        try:
            units[big:big + 1] = split_in_two(units[big])
        except ValueError:
            if len(units) >= n_chunks:
                break
            raise ValueError(f"Report text too short to form {n_chunks} chunks")

    # ---------- 4. exactly n_chunks contiguous groups, balanced (DP) ----------
    m = len(units)
    pre = [0]
    for u in units:
        pre.append(pre[-1] + len(u["text"]))
    target = pre[-1] / n_chunks

    def cost(i, j):
        c = ((pre[j] - pre[i]) - target) ** 2 / target ** 2
        if i > 0 and not units[i]["start"]:
            c += 0.1                              # penalty: cutting inside a section
        return c

    INF = float("inf")
    dp = [[INF] * (m + 1) for _ in range(n_chunks + 1)]
    back = [[0] * (m + 1) for _ in range(n_chunks + 1)]
    dp[0][0] = 0.0
    for k in range(1, n_chunks + 1):
        for j in range(k, m - (n_chunks - k) + 1):
            for i in range(k - 1, j):
                v = dp[k - 1][i] + cost(i, j)
                if v < dp[k][j]:
                    dp[k][j], back[k][j] = v, i
    spans, j = [], m
    for k in range(n_chunks, 0, -1):
        i = back[k][j]
        spans.append((i, j))
        j = i
    spans.reverse()

    # ---------- 5. build the final chunk strings ----------
    chunks = []
    for i, j in spans:
        g = units[i:j]
        text = "\n\n".join(u["text"] for u in g)
        if section_context and not g[0]["start"] and g[0]["heading"]:  # keep section context
            text = f"[Section: {g[0]['heading']}]\n{text}"
        chunks.append(text)

    assert len(chunks) == n_chunks
    return (chunks, report) if return_report else chunks

# %%
def prepare_rag_chunks(
    pdf_path: str,
    collection_name: str = "medical_reports",
    embed_model=None
):

    if embed_model is None:
        embed_model = HuggingFaceEmbedding(
            model_name="BAAI/bge-small-en-v1.5"
        )

    chunks_7 = pdf_to_7_chunks(pdf_path)

    chunk_doc1 = chunks_7[0]
    chunk_doc2 = chunks_7[1]
    chunk_doc3 = chunks_7[2] # pyrefly: ignore[bad-index]
    chunk_doc4 = chunks_7[3] # pyrefly: ignore[bad-index]
    chunk_doc5 = chunks_7[4] # pyrefly: ignore[bad-index]
    chunk_doc6 = chunks_7[5] # pyrefly: ignore[bad-index]
    chunk_doc7 = chunks_7[6] # pyrefly: ignore[bad-index]

    chunks_docs = [
        chunk_doc1, chunk_doc2, chunk_doc3,
        chunk_doc4, chunk_doc5, chunk_doc6, chunk_doc7
    ]

    chunks_7_embeddings = embed_model.get_text_embedding_batch(chunks_7)

    embeddings_1 = chunks_7_embeddings[0]
    embeddings_2 = chunks_7_embeddings[1]
    embeddings_3 = chunks_7_embeddings[2]
    embeddings_4 = chunks_7_embeddings[3]
    embeddings_5 = chunks_7_embeddings[4]
    embeddings_6 = chunks_7_embeddings[5]
    embeddings_7 = chunks_7_embeddings[6]

    embeddin = [
        embeddings_1, embeddings_2, embeddings_3,
        embeddings_4, embeddings_5, embeddings_6, embeddings_7
    ]

    # Create ChromaDB client and collection
    client = Client()
    collection = client.get_or_create_collection(
        name=collection_name
    )

    # Create IDs for embedding vectors
    ids = [
        "chunk_1", "chunk_2", "chunk_3",
        "chunk_4", "chunk_5", "chunk_6", "chunk7_"
    ]

    # Store original text and embeddings
    collection.add(
        ids=ids,
        documents=chunks_docs, # pyrefly: ignore[bad-argument-type]
        embeddings=embeddin # pyrefly: ignore[bad-argument-type]
    )

    return collection, embed_model
# %%
 # pyrefly: ignore

# %% [markdown]
# # **Building RAG**

# %% [markdown]
# ### ***Downloading Baai model for encoder[ richer embeddings] , converting text into embeddings vectors***

# %%


# %%


# %% [markdown]
# ### **Convert the simplified report into embeddings**

# %%


# %%

# given embeddings to chroma collection


# %% [markdown]
# ### **Connect to the chromadb Client**

# %%
 


# %% [markdown]
# ### **Create ids for embeddings vectors [kind of splitting chunks]**
# ##### **where id-1 = page_1.**
# ##### **Chunk_1 = Page_1.**

# %%



# %% [markdown]
# ### **We also need the original text  ChromaDB stores the readable content alongside the vector**

# %%

# %% [markdown]
# ### **creating Embeddings of question and Sending them to chromadb.**
# ### **To retreive the specific matched snippets[chunks].**

# %%
def retrieve_relevant_chunks(collection, embed_model, query_text: str):

    query_embeddings = embed_model.get_text_embedding(query_text)

    results = collection.query(
        query_embeddings=[query_embeddings],
        n_results=3
    )

    print(f"results: {results['documents']}\n")

    retrieved_chunk = results['documents'][0]

    for chunk in retrieved_chunk:
        print(chunk)

    return retrieved_chunk

def generate_rag_answer(retrieved_chunk, query_text: str):

    rag_template = ChatPromptTemplate.from_messages([
        ("system", """
        You are a medical textbook assistant.
        Answer using ONLY the provided context.
        If the answer is not available in the context, say so.
        """),
        ("human", """
        Context:
        {context}

        Question:
        {question}
        """)
    ])

    rag_chain = rag_template | google_llm # pyrefly: ignore

    final_answer = rag_chain.invoke({
        "context": "\n".join(retrieved_chunk),
        "question": query_text
    })

    # Extract only readable text from Gemini's response.
    content = final_answer.content

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, str):
                text_parts.append(block)

            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    text_parts.append(text)

        answer_text = "\\n\\n".join(text_parts).strip()

        if answer_text:
            return answer_text

        raise ValueError("Gemini returned no readable text.")

    raise TypeError(
        f"Unexpected Gemini content type: {type(content).__name__}"
    )
# %% [markdown]
# 

# %% [markdown]
# ### **Using google llm, FreeLLMAPI can steel the information**
# #### **Importing google LLM**

# %
# %% [markdown]
# ### **Now pass the query and answer [content] to the google LLM**

# %%

# %%



