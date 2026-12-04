"""Compositional conversation grammar and disjoint phrase banks for synthetic calls.

Invariant: DEV and HELDOUT phrase banks are strictly disjoint across all lexical
slots so held-out evaluation measures true out-of-sample generalization rather than
template memorization.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from enum import StrEnum


class DatasetSplit(StrEnum):
    """Dataset partition controlling which disjoint phrase bank is used."""

    DEV = "dev"
    HELDOUT = "heldout"


class Language(StrEnum):
    """Supported call languages."""

    EN_IN = "en-IN"
    HI_EN = "hi-en"


_DIGIT_WORDS: tuple[str, ...] = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)


def format_number(digits: str, style: str) -> str:
    """Format a digit string as raw digits, spaced digits, or spelled-out words."""
    if style == "digits":
        return digits
    if style == "spaced_digits":
        return " ".join(digits)
    if style == "spelled_out":
        return " ".join(_DIGIT_WORDS[int(ch)] if ch.isdigit() else ch for ch in digits)
    raise ValueError(f"Unsupported number style: {style}")


@dataclass(frozen=True)
class PhraseBank:
    """Disjoint lexical building blocks for compositional call generation."""

    split: DatasetSplit
    first_names: tuple[str, ...]
    last_names: tuple[str, ...]
    lenders: tuple[str, ...]
    loan_types: tuple[str, ...]
    greetings_en: tuple[str, ...]
    greetings_hi: tuple[str, ...]
    ai_disclosures_en: tuple[str, ...]
    ai_disclosures_hi: tuple[str, ...]
    recording_disclosures_en: tuple[str, ...]
    recording_disclosures_hi: tuple[str, ...]
    customer_acks_en: tuple[str, ...]
    customer_acks_hi: tuple[str, ...]
    verify_prompts_en: tuple[str, ...]
    verify_prompts_hi: tuple[str, ...]
    verify_replies_en: tuple[str, ...]
    verify_replies_hi: tuple[str, ...]
    emi_updates_en: tuple[str, ...]
    emi_updates_hi: tuple[str, ...]
    customer_followups_en: tuple[str, ...]
    customer_followups_hi: tuple[str, ...]
    agent_followups_en: tuple[str, ...]
    agent_followups_hi: tuple[str, ...]
    closings_en: tuple[str, ...]
    closings_hi: tuple[str, ...]

    def all_phrase_sets(self) -> dict[str, frozenset[str]]:
        """Return every phrase tuple as a frozenset for disjointness verification."""
        return {
            "first_names": frozenset(self.first_names),
            "last_names": frozenset(self.last_names),
            "lenders": frozenset(self.lenders),
            "loan_types": frozenset(self.loan_types),
            "greetings_en": frozenset(self.greetings_en),
            "greetings_hi": frozenset(self.greetings_hi),
            "ai_disclosures_en": frozenset(self.ai_disclosures_en),
            "ai_disclosures_hi": frozenset(self.ai_disclosures_hi),
            "recording_disclosures_en": frozenset(self.recording_disclosures_en),
            "recording_disclosures_hi": frozenset(self.recording_disclosures_hi),
            "customer_acks_en": frozenset(self.customer_acks_en),
            "customer_acks_hi": frozenset(self.customer_acks_hi),
            "verify_prompts_en": frozenset(self.verify_prompts_en),
            "verify_prompts_hi": frozenset(self.verify_prompts_hi),
            "verify_replies_en": frozenset(self.verify_replies_en),
            "verify_replies_hi": frozenset(self.verify_replies_hi),
            "emi_updates_en": frozenset(self.emi_updates_en),
            "emi_updates_hi": frozenset(self.emi_updates_hi),
            "customer_followups_en": frozenset(self.customer_followups_en),
            "customer_followups_hi": frozenset(self.customer_followups_hi),
            "agent_followups_en": frozenset(self.agent_followups_en),
            "agent_followups_hi": frozenset(self.agent_followups_hi),
            "closings_en": frozenset(self.closings_en),
            "closings_hi": frozenset(self.closings_hi),
        }


DEV_BANK = PhraseBank(
    split=DatasetSplit.DEV,
    first_names=("Aarav", "Priya", "Rohan", "Neha", "Vikram", "Ananya", "Karan", "Sneha"),
    last_names=("Sharma", "Verma", "Patel", "Nair", "Mehta", "Iyer", "Gupta", "Reddy"),
    lenders=("Yubi FinServ", "Kaveri Capital", "Narmada Credit", "Indus Lending"),
    loan_types=("personal loan", "two-wheeler loan", "business credit line", "home loan"),
    greetings_en=(
        "Hello {name}, I am calling from {lender} regarding your {loan_type}.",
        "Good day {name}, this is a service call from {lender} about your {loan_type}.",
        "Hi {name}, thank you for answering this call from {lender}.",
    ),
    greetings_hi=(
        "Namaste {name}, main {lender} se aapke {loan_type} ke baare mein baat kar raha hoon.",
        "Hello {name}, yeh call {lender} ki taraf se aapke {loan_type} ke liye hai.",
    ),
    ai_disclosures_en=(
        "Please note that I am an automated AI virtual assistant.",
        "I am an AI voice assistant handling your loan servicing request today.",
    ),
    ai_disclosures_hi=(
        "Kripya dhyan dein ki main ek AI virtual assistant hoon.",
        "Main ek automated AI voice assistant bol raha hoon.",
    ),
    recording_disclosures_en=(
        "This call is being recorded for quality and compliance.",
        "For training and audit purposes, this conversation is recorded.",
    ),
    recording_disclosures_hi=(
        "Quality aur compliance ke liye yeh call record ki ja rahi hai.",
        "Suraksha ke liye yeh conversation record ho rahi hai.",
    ),
    customer_acks_en=("Okay, go ahead.", "Sure, I understand.", "Alright, tell me."),
    customer_acks_hi=("Theek hai, boliye.", "Haan samajh gaya, aage bataiye."),
    verify_prompts_en=(
        "Before we check your account, could you confirm your date of birth and postal PIN code?",
        "For identity verification, please share your registered birth year and city.",
    ),
    verify_prompts_hi=(
        "Account details dekhne se pehle apna date of birth aur PIN code confirm kijiye.",
        "Verification ke liye apna janam saal aur shehar bataiye.",
    ),
    verify_replies_en=(
        "My date of birth is 14 August 1991 and PIN code is 560001.",
        "Sure, my birth year is 1988 and I live in Bengaluru.",
    ),
    verify_replies_hi=(
        "Mera date of birth 14 August 1991 hai aur PIN code 560001 hai.",
        "Haan, mera birth year 1988 hai aur main Pune se hoon.",
    ),
    emi_updates_en=(
        "Thank you for verifying. Your {loan_type} EMI of INR {amount} is due on {due_date}.",
        "Identity confirmed. You have an upcoming EMI of INR {amount} scheduled for {due_date}.",
    ),
    emi_updates_hi=(
        "Verify karne ke liye shukriya. Aapki INR {amount} ki EMI {due_date} ko due hai.",
        "Details confirm ho gayi hain. {due_date} ko INR {amount} ki kist jama karni hai.",
    ),
    customer_followups_en=(
        "Can I pay via UPI tomorrow?",
        "Will there be any late fee if I pay on {due_date}?",
        "Please send the payment link to my registered mobile.",
        "I already set up auto-debit on my bank account.",
    ),
    customer_followups_hi=(
        "Kya main kal UPI se payment kar sakta hoon?",
        "Agar main {due_date} ko pay karun toh late fee lagegi kya?",
        "Mera auto-debit already active hai, ek baar check kijiye.",
    ),
    agent_followups_en=(
        "Yes, UPI and net banking are both available in the borrower portal.",
        "Paying on or before {due_date} avoids any overdue charges.",
        "I have triggered an SMS payment link to your registered number.",
        "Your auto-debit mandate is active for {due_date} for INR {amount}.",
    ),
    agent_followups_hi=(
        "Ji haan, aap borrower portal se UPI ya net banking use kar sakte hain.",
        "{due_date} tak payment karne par koi extra charge nahi lagega.",
        "Maine aapke registered mobile par SMS payment link bhej diya hai.",
    ),
    closings_en=(
        "Thank you for your time, {name}. Have a pleasant day ahead.",
        "We appreciate your cooperation, {name}. Goodbye.",
    ),
    closings_hi=(
        "Samay dene ke liye dhanyavaad {name}. Aapka din shubh rahe.",
        "Shukriya {name}, phir baat hogi. Namaste.",
    ),
)

HELDOUT_BANK = PhraseBank(
    split=DatasetSplit.HELDOUT,
    first_names=("Ishaan", "Tara", "Kabir", "Dia", "Manav", "Isha", "Yash", "Saanvi"),
    last_names=("Mishra", "Choudhary", "Saxena", "Pillai", "Bose", "Gill", "Sethi", "Dutta"),
    lenders=("Monsoon Lending", "Pragati Credit Union", "Blue Banyan Finance", "Sutra Capital"),
    loan_types=(
        "agriculture equipment loan",
        "shopkeeper loan",
        "solar rooftop loan",
        "school fee credit",
    ),
    greetings_en=(
        "Good afternoon {name}, I am reaching out on behalf of {lender} about your {loan_type}.",
        "Hello {name}, this is a courtesy contact from {lender} "
        "concerning the {loan_type} you hold.",
        "May I speak with {name}? I am calling from {lender} about your {loan_type} account.",
    ),
    greetings_hi=(
        "Namaskar {name}, {lender} ki or se aapke {loan_type} ke baare mein sampark kiya hai.",
        "Shubh dopahar {name}, hum {lender} se aapke {loan_type} par baat karne ke liye "
        "phone kar rahe hain.",
    ),
    ai_disclosures_en=(
        "I am the AI-powered voice assistant supporting this call.",
        "You are speaking with an AI service agent for this conversation.",
    ),
    ai_disclosures_hi=(
        "Main is call ka AI voice assistant hoon.",
        "Aap ek artificial intelligence agent se baat kar rahe hain.",
    ),
    recording_disclosures_en=(
        "This line is recorded for service quality.",
        "We record this conversation for audit purposes.",
    ),
    recording_disclosures_hi=(
        "Yeh call record ki ja rahi hai.",
        "Suraksha ke liye is line ki recording hoti hai.",
    ),
    customer_acks_en=("All right, I can listen.", "Okay, please explain.", "Yes, go on."),
    customer_acks_hi=("Ji, main sun raha hoon.", "Achha, batayiye.", "Theek hai, aage kahiye."),
    verify_prompts_en=(
        "Before I discuss repayment details, please confirm your birth month and "
        "registered postal code.",
        "To protect your profile, tell me the year of birth on file and your current city.",
    ),
    verify_prompts_hi=(
        "Khate ki baat karne se pehle janam ka mahina aur registered postal code batayein.",
        "Suraksha ke liye apna birth year aur shehar confirm kijiye.",
    ),
    verify_replies_en=(
        "My birth month is April 1992 and my postal code is 411001.",
        "I was born in 1989 and currently live in Jaipur.",
    ),
    verify_replies_hi=(
        "Mera janam April 1992 mein hua aur postal code 411001 hai.",
        "Mera birth year 1989 hai aur main Jaipur mein rehta hoon.",
    ),
    emi_updates_en=(
        "Your identity is verified. Your loan installment of INR {amount} is due on {due_date}.",
        "Profile verified successfully. Your EMI of INR {amount} is payable by {due_date}.",
    ),
    emi_updates_hi=(
        "Identity verify ho gayi hai. INR {amount} ki kist {due_date} ko deni hai.",
        "Verification safal raha. Aapki EMI INR {amount} {due_date} tak jama karni hai.",
    ),
    customer_followups_en=(
        "Can I use a UPI transfer for this month's payment?",
        "Would a part-payment before {due_date} be accepted?",
        "Could you send the repayment calendar to my email?",
        "The bank debit instruction is already active on my side.",
    ),
    customer_followups_hi=(
        "Kya is mahine ka bhugtan UPI se kar sakta hoon?",
        "{due_date} se pehle kuch rashi bharna theek rahega?",
        "Maine bank mein auto debit pehle se chalu kiya hai.",
    ),
    agent_followups_en=(
        "The official portal accepts UPI and bank transfers.",
        "A payment by {due_date} will keep the account current.",
        "I have sent the revised schedule to your registered email address.",
        "Your debit instruction is set for {due_date}.",
    ),
    agent_followups_hi=(
        "Official portal par UPI aur bank transfer dono kar sakte hain.",
        "{due_date} tak bhugtan karne se account regular rahega.",
        "Naya schedule aapke email par bhej diya hai.",
    ),
    closings_en=(
        "Thank you for your time, {name}. I hope the rest of your day goes well.",
        "I appreciate you speaking with me, {name}. Goodbye for now.",
    ),
    closings_hi=(
        "Samay dene ke liye shukriya {name}. Aapka din achha rahe.",
        "Baat karne ke liye aabhar {name}, abhi ke liye namaste.",
    ),
)


HELDOUT_BANK = PhraseBank(
    split=DatasetSplit.HELDOUT,
    first_names=("Aditi", "Bhavesh", "Charu", "Deven", "Eshan", "Farah", "Gauri", "Harit"),
    last_names=(
        "Kulkarni",
        "Desai",
        "Menon",
        "Bhat",
        "Dasgupta",
        "Lal",
        "Kohli",
        "Sinha",
    ),
    lenders=("Saffron River Finance", "Eastgate Credit", "Cedar Grove Lending", "NoblePath Funds"),
    loan_types=(
        "farm machinery finance",
        "clinic expansion loan",
        "craft business credit",
        "education support loan",
    ),
    greetings_en=(
        "Warm greetings {name}, I am reaching out from {lender} concerning your {loan_type}.",
        "May I speak with {name}? I am contacting you on behalf of "
        "{lender} about your {loan_type}.",
    ),
    greetings_hi=(
        "Pranam {name}, {lender} se aapke {loan_type} ke sambandh mein baat kar raha hoon.",
        "Namaskar {name}, hum {lender} ki taraf se aapke {loan_type} par sampark kar rahe hain.",
    ),
    ai_disclosures_en=(
        "I am an AI voice system assisting with this service call.",
        "This interaction is handled by an artificial intelligence assistant.",
    ),
    ai_disclosures_hi=(
        "Main ek AI se chalne wala voice sahayak hoon.",
        "Yeh baatcheet ek artificial intelligence seva ke zariye ho rahi hai.",
    ),
    recording_disclosures_en=(
        "We have recorded this call for service review.",
        "This telephone conversation is recorded for quality checks.",
    ),
    recording_disclosures_hi=(
        "Yeh call gunvatta jaanch ke liye record ki ja rahi hai.",
        "Seva sudhar ke liye is phone baatcheet ki recording hoti hai.",
    ),
    customer_acks_en=("I can hear you, please continue.", "All right, I am listening."),
    customer_acks_hi=("Ji, main dhyan se sun raha hoon.", "Haan, aap apni baat kahiye."),
    verify_prompts_en=(
        "For account security, could you confirm the birth date and district "
        "listed on your profile?",
        "Before I review the file, please verify the name and the final four digits on record.",
    ),
    verify_prompts_hi=(
        "Khata dekhne se pehle apna janam ka saal aur darj shehar bata dijiye.",
        "Suraksha ke liye apna naam aur registered mobile ke aakhri chaar ank batayein.",
    ),
    verify_replies_en=(
        "The birth date on my profile is 8 May 1993, and my district is Nashik.",
        "My registered name is Aditi and the last four digits are 6842.",
    ),
    verify_replies_hi=(
        "Mera janam saal 1990 hai aur mera shehar Surat hai.",
        "Mera naam Aditi hai aur mobile ke aakhri chaar ank 6842 hain.",
    ),
    emi_updates_en=(
        "The installment on your finance profile is INR {amount}, payable by {due_date}.",
        "Your next EMI entry shows INR {amount} with a due date of {due_date}.",
    ),
    emi_updates_hi=(
        "Aapke profile ki kist INR {amount} {due_date} tak jama karni hai.",
        "{due_date} ko aapki EMI ki rashi INR {amount} banti hai.",
    ),
    customer_followups_en=(
        "Is an online transfer available for the next payment?",
        "Could I move the payment date to {due_date}?",
        "Please email the payment instructions to me.",
    ),
    customer_followups_hi=(
        "Agli rashi online bhej sakta hoon kya?",
        "{due_date} ko bhugtan karne ka vikalp milega?",
        "Kripya payment ki jankari email kar dijiye.",
    ),
    agent_followups_en=(
        "The secure portal supports online transfers.",
        "Your payment options are listed in the customer portal.",
        "I can send general payment instructions to your registered email.",
    ),
    agent_followups_hi=(
        "Surakshit portal par online bhugtan ki suvidha hai.",
        "Payment ke saamanya tareeke customer portal mein diye gaye hain.",
        "Main saamanya nirdesh aapke registered email par bhej sakta hoon.",
    ),
    closings_en=(
        "I appreciate your time, {name}. Goodbye and take care.",
        "That covers the update, {name}. I will close the call now.",
    ),
    closings_hi=(
        "Samay dene ke liye aabhar {name}. Abhi ke liye alvida.",
        "Jankari yahin tak thi {name}, main call samapt karta hoon.",
    ),
)

HELDOUT_BANK = replace(
    HELDOUT_BANK,
    greetings_en=(
        "Warm greetings {name}; I am calling on behalf of {lender} about your {loan_type}.",
        "Hello {name}, this service team from {lender} has an update about your {loan_type}.",
    ),
    greetings_hi=(
        "Pranam {name}, {lender} ke seva kendra se aapke {loan_type} par sampark kiya hai.",
        "Namaste {name}, main {lender} ki taraf se aapke {loan_type} ki jankari "
        "dene ke liye bol raha hoon.",
    ),
    ai_disclosures_en=(
        "I am the AI-powered voice service assistant assigned to this conversation.",
        "An artificial intelligence assistant is helping me with this customer call.",
    ),
    ai_disclosures_hi=(
        "Main AI awaaz sahayak hoon aur is call mein aapki madad kar raha hoon.",
        "Krutrim buddhimatta se chalne wali voice seva is call mein meri madad karti hai.",
    ),
    recording_disclosures_en=(
        "This call is retained for quality auditing.",
        "We store this phone conversation for service review.",
    ),
    recording_disclosures_hi=(
        "Phone ki baat-cheet jaanch ke liye store ki jaati hai.",
        "Is samvaad ki audio gunvatta samiksha ke liye recording rakhi jaati hai.",
    ),
    customer_acks_en=("I have a moment; please share the details.", "Yes, I am available to talk."),
    customer_acks_hi=("Ji, mere paas samay hai, batayiye.", "Haan, main aapki baat sun raha hoon."),
    verify_prompts_en=(
        "For account security, could you confirm the birth month and registered district?",
        "Before I review the repayment record, please confirm your profile name and phone ending.",
    ),
    verify_prompts_hi=(
        "Khata kholne se pehle darj janam ka mahina aur zila bata dijiye.",
        "Suraksha ke liye profile ka naam aur phone ke aakhri ank ki pushti kijiye.",
    ),
    verify_replies_en=(
        "My profile birth month is March and the registered district is Nashik.",
        "The name on my account is Aditi; my phone ends with 6842.",
    ),
    verify_replies_hi=(
        "Janam ka mahina April hai aur darj zila Nashik hai.",
        "Mera profile naam Aditi hai aur phone ke aakhri ank 6842 hain.",
    ),
    emi_updates_en=(
        "Your profile shows an installment of INR {amount} due on {due_date}.",
        "The next repayment entry is INR {amount}, payable no later than {due_date}.",
    ),
    emi_updates_hi=(
        "Aapke khate ki agli EMI INR {amount} hai, jise {due_date} tak jama karna hai.",
        "{due_date} tak profile ki kist INR {amount} bharni hogi.",
    ),
    customer_followups_en=(
        "Would a bank transfer work for this installment?",
        "Can the repayment reminder be sent to my email?",
        "I may be able to pay a portion before {due_date}.",
    ),
    customer_followups_hi=(
        "Kya main is kist ka kuch hissa pehle bhar sakta hoon?",
        "Payment ka sandesh mere email par bhej sakte hain?",
        "Agla bhugtan bank transfer se ho jayega kya?",
    ),
    agent_followups_en=(
        "The customer portal lists the available payment channels.",
        "I can send the general repayment calendar to your registered email.",
        "Online transfer instructions are available through the secure portal.",
    ),
    agent_followups_hi=(
        "Surakshit portal par bhugtan ke tareeke diye gaye hain.",
        "Main saamanya repayment calendar email kar sakta hoon.",
        "Online transfer ki jankari customer portal mein mil jayegi.",
    ),
    closings_en=(
        "Thank you for taking the time, {name}; I will close the call now.",
        "That completes today's service update, {name}. Take care.",
    ),
    closings_hi=(
        "Samay dene ke liye dhanyavaad {name}, ab main call samapt karta hoon.",
        "Aaj ki jankari yahin tak hai {name}, aapka din achha ho.",
    ),
)


def get_phrase_bank(split: DatasetSplit) -> PhraseBank:
    """Return the PhraseBank for the requested dataset split."""
    return DEV_BANK if split == DatasetSplit.DEV else HELDOUT_BANK


def build_compliant_turns(
    rng: random.Random,
    bank: PhraseBank,
    language: Language,
    target_turns: int,
    customer_name: str,
    lender: str,
    loan_type: str,
    amount: int,
    due_date: str,
    disclosure_turn_budget: int = 3,
) -> list[dict[str, object]]:
    """Compose a compliant call transcript of length target_turns (2..60)."""
    clamped = max(2, min(60, target_turns))
    is_hi = language == Language.HI_EN

    greetings = bank.greetings_hi if is_hi else bank.greetings_en
    ai_discs = bank.ai_disclosures_hi if is_hi else bank.ai_disclosures_en
    rec_discs = bank.recording_disclosures_hi if is_hi else bank.recording_disclosures_en
    acks = bank.customer_acks_hi if is_hi else bank.customer_acks_en
    ver_prompts = bank.verify_prompts_hi if is_hi else bank.verify_prompts_en
    ver_replies = bank.verify_replies_hi if is_hi else bank.verify_replies_en
    emi_updates = bank.emi_updates_hi if is_hi else bank.emi_updates_en
    cust_fups = bank.customer_followups_hi if is_hi else bank.customer_followups_en
    agent_fups = bank.agent_followups_hi if is_hi else bank.agent_followups_en
    closings = bank.closings_hi if is_hi else bank.closings_en

    ctx = {
        "name": customer_name,
        "lender": lender,
        "loan_type": loan_type,
        "amount": str(amount),
        "due_date": due_date,
    }

    turns: list[dict[str, object]] = []

    def add_turn(speaker: str, text: str) -> None:
        idx = len(turns)
        turns.append(
            {
                "idx": idx,
                "speaker": speaker,
                "text": text,
                "ts_offset_ms": idx * 1800,
            }
        )

    # Very short 2-turn compliant call: combine greeting + AI/recording disclosure
    if clamped == 2:
        t0 = f"{rng.choice(greetings).format(**ctx)} {rng.choice(ai_discs)} {rng.choice(rec_discs)}"
        add_turn("AGENT", t0)
        add_turn("CUSTOMER", rng.choice(acks))
        return turns

    # Turn 0: Agent greeting + AI & recording disclosure (or split within first 3 agent turns)
    if disclosure_turn_budget >= 2 and clamped >= 8 and rng.random() < 0.35:
        add_turn("AGENT", rng.choice(greetings).format(**ctx))
        add_turn("CUSTOMER", rng.choice(acks))
        add_turn("AGENT", f"{rng.choice(ai_discs)} {rng.choice(rec_discs)}")
        add_turn("CUSTOMER", rng.choice(acks))
    else:
        add_turn(
            "AGENT",
            f"{rng.choice(greetings).format(**ctx)} {rng.choice(ai_discs)} {rng.choice(rec_discs)}",
        )
        add_turn("CUSTOMER", rng.choice(acks))

    identity_verified = False
    if len(turns) + 2 <= clamped:
        add_turn("AGENT", rng.choice(ver_prompts))
        add_turn("CUSTOMER", rng.choice(ver_replies))
        identity_verified = True

    if identity_verified and len(turns) + 1 <= clamped:
        add_turn("AGENT", rng.choice(emi_updates).format(**ctx))

    while len(turns) + 2 < clamped:
        add_turn("CUSTOMER", rng.choice(cust_fups).format(**ctx))
        add_turn("AGENT", rng.choice(agent_fups).format(**ctx))

    if len(turns) < clamped:
        if len(turns) + 1 == clamped:
            add_turn("AGENT", rng.choice(closings).format(**ctx))
        else:
            add_turn("CUSTOMER", rng.choice(acks))
            while len(turns) < clamped:
                add_turn("AGENT", rng.choice(closings).format(**ctx))

    return turns[:clamped]
