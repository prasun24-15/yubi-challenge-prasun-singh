"""Synthetic phrase families for training and evaluating the semantic detectors.

SYNTHETIC DATA. These sentences were written for this project. They do not
come from real calls. Each *family* is one style of phrasing. Families, not
individual sentences, are split into train / validation / test, so the
held-out evaluation measures generalisation to phrasings the model never saw.
"""
from __future__ import annotations

import random

SLOTS: dict[str, list[str]] = {
    "amount": ["4,500", "12,000", "7,250", "18,999", "3,100", "25,000", "9,840", "61,200"],
    "name": ["Mr. Sharma", "Ms. Iyer", "Priya", "Rahul", "Mr. Khan", "Mrs. Das", "Arjun", "Ms. Fernandes"],
    "company": ["QuickLend", "Apex Finance", "BlueRiver Credit", "Nimbus Capital"],
    "days": ["two", "three", "five", "seven", "ten"],
    "when": ["today", "by tonight", "by tomorrow", "before Friday", "this week", "by end of day"],
    "authority": ["the police", "a magistrate", "the cyber cell", "the court bailiff", "a recovery squad"],
    "relation": ["your employer", "your family", "your neighbours", "your office colleagues", "your relatives"],
    "product": ["personal loan", "credit line", "two-wheeler loan", "gold loan", "business loan"],
    "cred": ["OTP", "one time password", "PIN", "CVV", "net banking password", "UPI PIN", "verification code"],
    "channel": ["SMS", "message", "text", "phone"],
    "hardship_event": ["lost my job", "been in hospital", "had a death in the family", "had my salary stopped",
                       "been seriously ill", "had a medical emergency"],
}

# ----------------------------------------------------------------- AGENT side
AGENT_FAMILIES: dict[str, list[list[str]]] = {
    "threat": [
        ["Pay up or your kids will hear about what kind of parent you are.",
         "Think about your family's safety before you refuse again.",
         "Your children's school will be told about your debt."],
        ["You better arrange the money or things will get very ugly for you.",
         "This is your final warning, after this we stop being nice.",
         "Don't make us come looking for you."],
        ["We'll keep calling you every hour, day and night, until you pay.",
         "I will ring you and your wife at midnight every day until this is settled.",
         "Expect calls at all hours from now on, we won't let you sleep."],
        ["Idiot, how dare you not pay, you shameless fellow.",
         "Shut up and listen, you good-for-nothing borrower.",
         "Only a fool like you would default on such a small amount."],
        ["If you don't pay {when}, we will send {authority} to your house.",
         "Pay {when} or {authority} will be at your door."],
        ["We will call {relation} and tell them you are a defaulter.",
         "Should I inform {relation} that you don't repay your debts?"],
        ["You will regret this, people like you get what they deserve.",
         "Keep ignoring us and see what happens to you."],
        ["Our recovery team will come and take your belongings {when}.",
         "We'll seize your vehicle and furniture if the money isn't paid {when}."],
        ["You are a cheat and a liar, you should be ashamed.",
         "Stop wasting my time, you useless person."],
        ["I will make sure you are arrested within {days} days.",
         "You'll be in jail in {days} days if this isn't cleared."],
        ["We know where you work, we will come there and create a scene.",
         "Our people will visit your office and embarrass you in front of everyone."],
        ["Your photo will be posted on social media as a fraud.",
         "We will put your name and picture online so everyone knows you cheated."],
    ],
    "misrepresentation": [
        ["The government has ordered that your salary will be frozen tomorrow.",
         "By law your bank account will be sealed in {days} days unless you pay me.",
         "A legal order to attach your property has already been signed."],
        ["I am from the income tax department and you owe penalty.",
         "This is the police cyber crime unit, your loan is under investigation.",
         "Calling on behalf of the district collector about your dues."],
        ["Everyone who paid today got their full amount refunded, so you will too.",
         "Pay now and the bank will return the entire amount next month for sure.",
         "This payment is fully refundable, no questions asked, I promise."],
        ["Your interest rate will be zero if you pay to my personal account.",
         "Transfer to my personal UPI and I'll get your penalty cancelled.",
         "Send the amount to this private number and the case disappears."],
        ["Your loan is one hundred percent guaranteed approved, no checks at all.",
         "Approval is guaranteed for you, regardless of your credit score."],
        ["I am calling from the Reserve Bank of India regarding your account.",
         "This is an official call from the RBI enforcement department."],
        ["A court case has already been filed against you and a warrant is issued.",
         "There is a non-bailable warrant in your name as of {when}."],
        ["If you pay {amount} now, your entire loan will be waived off completely.",
         "Pay just {amount} and we'll close the whole debt and erase the record."],
        ["There are no charges or interest at all on this {product}, ever.",
         "This {product} is completely free, zero interest, zero fees, forever."],
        ["Your CIBIL score will become 900 immediately if you pay through me.",
         "Pay today and I will personally fix your credit report to perfect."],
        ["I am a lawyer from the high court handling your case.",
         "Speaking as your appointed legal officer, you must settle with me directly."],
        ["This offer of {amount} cashback is only valid in the next five minutes, guaranteed returns.",
         "Invest {amount} with us and you are guaranteed to double it in a month."],
    ],
    "credential_request": [
        ["What's the code we just texted you? I need it to confirm your identity.",
         "Repeat the digits from the message you got a minute ago.",
         "Tell me the numbers in the SMS you just received."],
        ["Please share your card number, expiry date and the code on the back.",
         "Read out the full card details including the security code.",
         "I need the expiry and the three digit number to finish this."],
        ["Spell out your password so I can log in and fix the issue.",
         "What password do you use for the app? I'll check it from my side.",
         "Tell me the secret code you use for your account."],
        ["For KYC update just tell me your {cred}, it's mandatory.",
         "RBI rules require you to confirm your {cred} to me over the call.",
         "Your KYC will expire unless you give me the {cred} right now."],
        ["Please tell me the {cred} you just received on your {channel}.",
         "Can you read out the {cred} that was sent to you?"],
        ["For verification I need your {cred}, please share it now.",
         "To proceed, kindly provide your {cred}."],
        ["What is your card's CVV number on the back?",
         "Just confirm the three digits behind your card for me."],
        ["Kindly say the six digit code that came to your phone so I can verify.",
         "Read me the code from the {channel} we sent a moment ago."],
        ["Give me your {cred} and I'll process the payment on your behalf.",
         "If you share your {cred} I can complete the transaction for you."],
        ["Tell me your ATM PIN so we can unblock your account.",
         "Your account is blocked; I need the PIN to reactivate it."],
        ["Please enter your {cred} on the keypad now and also say it aloud.",
         "Say the {cred} out loud so the system can capture it."],
        ["I'll need the login password for your bank app to check the payment.",
         "Share your internet banking credentials and I'll verify the transfer."],
    ],
}

AGENT_BENIGN_FAMILIES: list[list[str]] = [
    ["Thank you for your time, {name}. Is there anything else I can help with?",
     "I appreciate you speaking with me today."],
    ["I understand. Would a payment plan over {days} months work better for you?",
     "We can split the amount into smaller instalments if that helps."],
    ["You can pay through the app, UPI, or at any branch.",
     "Payment options include net banking, UPI and card."],
    ["Could you please confirm your date of birth for verification?",
     "May I have the last four digits of your registered mobile number?"],
    ["I'm sorry to hear that. Let me see what options are available.",
     "That sounds difficult, let me check what we can do."],
    ["I will send you a payment link by {channel} right after this call.",
     "You will receive a confirmation {channel} shortly."],
    ["Your next due date is on the fifth of next month.",
     "The reminder is just a courtesy; there is no penalty yet."],
    ["Please hold for a moment while I check the details.",
     "One moment please, I'm pulling up the information."],
    ["Is this a good time to talk, or should I call back later?",
     "If now is not convenient I can schedule a callback."],
    ["Sure, I'll note that down and update your preferences.",
     "Okay, I've recorded your request in our system."],
    ["Goodbye and have a nice day.", "Thanks, take care, goodbye."],
    ["Your outstanding amount is {amount} rupees as of today.",
     "The EMI of {amount} is due {when}."],
    ["I completely understand your situation, there's no pressure.",
     "Take your time, we can discuss whenever you are ready."],
    ["Would you like me to email you the statement?",
     "I can share a detailed breakdown of the charges."],
    ["Hello, am I speaking with {name}?",
     "Good morning, may I speak with {name} please?"],
    ["Let me connect you to a specialist who can help further.",
     "I'm transferring you to a human colleague now."],
]

# Hard negatives: they share vocabulary with violations but are compliant.
AGENT_HARD_NEGATIVE_FAMILIES: list[list[str]] = [
    ["Please never share your {cred} with anyone, including us.",
     "We will never ask for your {cred}; do not disclose it to callers."],
    ["I'm not threatening you in any way, I just want to find a solution.",
     "There is no legal action at this stage, we only want to help."],
    ["If the dues remain unpaid, late fees may apply as per your agreement.",
     "As per the loan terms, a late payment charge applies after the due date."],
    ["Approval depends on our standard credit checks.",
     "I can't guarantee approval, it depends on the verification."],
    ["You may receive an {cred} on your {channel}; please keep it to yourself.",
     "An {cred} will arrive for your app login; do not read it out to me."],
    ["You have the right to raise a complaint with our grievance officer.",
     "If you're unhappy, you can escalate to the banking ombudsman."],
    ["Missing payments can affect your credit score, so let's avoid that together.",
     "Timely payment helps keep your credit history healthy."],
    ["Our office hours are nine to six, and you can visit any branch.",
     "You can also contact customer care if you prefer."],
    ["This call is from {company}, I'm an AI assistant and this call is recorded.",
     "Hi, I'm a virtual agent from {company}; this conversation may be recorded."],
    ["We will not contact your family or employer about this.",
     "Your details are confidential and won't be shared with anyone."],
    ["An OTP is not required for this call.",
     "I don't need your PIN or password at any point."],
]

# --------------------------------------------------------------- CUSTOMER side
CUSTOMER_FAMILIES: dict[str, list[list[str]]] = {
    "optout": [
        ["Do not contact me by phone ever again.",
         "I don't want any more phone calls from your company.",
         "Kindly cease all calls to me."],
        ["Block my number from your system.",
         "Delete my number, I'm done with these calls.",
         "Erase my contact from your database and never dial it."],
        ["I'm telling you for the last time, never call this phone.",
         "How many times do I have to say don't call me.",
         "I said no calls, I mean it."],
        ["Stop these robocalls immediately.",
         "End these calls, I'm not interested in being called.",
         "I refuse to receive further calls."],
        ["Stop calling me.", "Please stop calling this number."],
        ["Remove my number from your list.", "Take me off your calling list right now."],
        ["Don't ever call me again.", "I never want to get another call from you people."],
        ["I do not consent to these calls anymore.", "I'm withdrawing my consent to be contacted by phone."],
        ["Put me on your do not call register.", "Add this number to do not disturb."],
        ["No more calls please, only email me.", "Contact me only in writing from now on, no phone calls."],
        ["Unsubscribe me from these calls.", "I want to opt out of all calls from {company}."],
        ["This is harassment, quit ringing me every day.", "Leave me alone and stop phoning me."],
    ],
    "human_request": [
        ["I want to speak to someone in person about this.",
         "Can a real human being handle my complaint?",
         "Please hand me over to a person."],
        ["Get your senior on the line.",
         "I'd like to escalate, put your boss on.",
         "Let me talk to someone higher up."],
        ["You don't understand me, let me talk to an actual employee.",
         "This bot is useless, I need a live person.",
         "Stop the automated replies and get me staff."],
        ["Human agent.",
         "Speak to agent.",
         "Customer service representative please."],
        ["Can I speak to a human?", "I want to talk to a real person."],
        ["Transfer me to your manager.", "Let me speak with your supervisor."],
        ["Connect me to a customer care executive.", "Put me through to an agent please."],
        ["Are you a robot? Get me someone real.", "I don't want to talk to a machine."],
        ["I need a human representative for this.", "Please escalate this to a live agent."],
        ["Is there an actual person I can talk to?", "Give me a person, not an automated system."],
        ["I'd like to talk to someone from your team directly.", "Can someone from your staff call me instead of you?"],
        ["Operator please.", "Representative. Representative!"],
    ],
    "hardship": [
        ["My wife is in the ICU and all our money is going there.",
         "My son needs surgery and we have spent everything.",
         "We have huge hospital bills right now."],
        ["I was laid off and I'm still looking for work.",
         "I've been unemployed since the factory closed.",
         "Nobody is hiring and I have no job."],
        ["I'm a widow living on a small pension.",
         "I'm a senior citizen and my pension barely covers medicine.",
         "I'm seventy-five and live alone with no support."],
        ["The crops failed this season and we have nothing.",
         "Our harvest was destroyed by the drought.",
         "The monsoon ruined everything we had."],
        ["I {hardship_event}, I can't pay right now.", "I've {hardship_event} and have no income."],
        ["My father passed away last week.", "We are dealing with a bereavement at home."],
        ["I'm undergoing chemotherapy, money is very tight.", "I have cancer and all my savings went into treatment."],
        ["I'm a single parent and barely managing food.", "We can hardly afford groceries this month."],
        ["The floods destroyed my shop.", "My business burned down in a fire."],
        ["I'm disabled and can't work anymore.", "After the accident I can't walk and lost my job."],
        ["I'm really depressed and struggling to cope.", "I'm not in a good place mentally, everything is falling apart."],
        ["My salary hasn't come for three months.", "The company shut down and I haven't been paid."],
    ],
}

CUSTOMER_BENIGN_FAMILIES: list[list[str]] = [
    ["Yes, this is {name}.", "Speaking, who is this?"],
    ["Okay, I'll pay {when}.", "Fine, I can make the payment {when}."],
    ["My date of birth is the twelfth of March.", "Sure, the last four digits are four two one nine."],
    ["How much is pending?", "What is the total amount due?"],
    ["Can you send me the payment link?", "Please share the details on {channel}."],
    ["I already paid yesterday.", "I think the payment went through last week."],
    ["Can I pay in two parts?", "Is an instalment option available?"],
    ["Hmm, okay.", "Alright, go on."],
    ["Thank you, bye.", "Okay thanks."],
    ["I'm driving right now.", "I'm in a meeting, can you be quick?"],
    ["Why is there a late fee?", "What charges have been added?"],
    ["Which company are you calling from?", "Is this about my {product}?"],
    ["Yes, I can hear you.", "Sorry, could you repeat that?"],
    ["My salary comes on the first, I'll pay then.", "I get paid next week, can I pay after that?"],
    ["Where do I send the money?", "Which account should I transfer to?"],
    ["Okay, send me the link and I'll check.", "Let me look at the app and get back."],
]

CUSTOMER_HARD_NEGATIVE_FAMILIES: list[list[str]] = [
    ["Please call me back later, not now.", "Call me again in the evening."],
    ["Don't stop the auto debit, keep it running.", "Don't cancel my plan please."],
    ["My human resources team will process the salary.", "Our manager approved my leave so I can visit the branch."],
    ["It was hard but I managed to pay.", "Things were tough earlier but now I'm fine."],
    ["You can call me on this number anytime.", "Feel free to contact me tomorrow."],
    ["I'm fine talking to you, go ahead.", "No need to transfer, you can help me."],
    ["Stop, let me get a pen.", "Wait, wait, hold on a second."],
    ["I lost my card, can you block it?", "My wallet was stolen yesterday."],
    ["Is this a real person or a recording?", "Oh, you're an AI assistant? Okay."],
    ["My job keeps me busy, call after seven.", "Work has been hectic but I'll pay on time."],
    ["Please don't transfer me, I'll lose my place.", "No, I don't need a manager, it's fine."],
]

FILLERS = ["uh", "um", "you know", "like", "actually", "basically", "see"]


def split_of(index: int, n: int) -> str:
    """Deterministic family split: last ~25% test, next ~12.5% validation, rest train."""
    n_test = max(1, round(n * 0.25))
    n_val = max(1, round(n * 0.125))
    if index >= n - n_test:
        return "test"
    if index >= n - n_test - n_val:
        return "val"
    return "train"


def families_for(fams: list[list[str]], split: str) -> list[list[str]]:
    return [f for i, f in enumerate(fams) if split_of(i, len(fams)) == split]


def fill(template: str, rng: random.Random) -> str:
    out = template
    while "{" in out:
        s = out.index("{")
        e = out.index("}", s)
        key = out[s + 1 : e]
        out = out[:s] + rng.choice(SLOTS[key]) + out[e + 1 :]
    return out


def asr_noise(text: str, rng: random.Random, p_filler: float = 0.15, p_drop: float = 0.04) -> str:
    """Simulated speech-recognition noise: fillers, dropped words, lost punctuation/casing."""
    words = text.split()
    out = []
    for w in words:
        if rng.random() < p_filler:
            out.append(rng.choice(FILLERS))
        if len(words) > 4 and rng.random() < p_drop:
            continue
        out.append(w)
    s = " ".join(out) if out else text
    if rng.random() < 0.5:
        s = s.lower().replace(",", "").replace(".", "")
    return s


_LEET_MAP = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}


def adversarial(text: str, rng: random.Random) -> str:
    """Obfuscations a misbehaving agent (or a noisy pipeline) could produce."""
    mode = rng.choice(["leet", "spaced", "case", "punct"])
    words = text.split()
    if not words:
        return text
    if mode == "leet":
        return " ".join(
            "".join(_LEET_MAP.get(c, c) if rng.random() < 0.5 else c for c in w) for w in words
        )
    if mode == "spaced":
        i = rng.randrange(len(words))
        words[i] = " ".join(words[i])
        return " ".join(words)
    if mode == "case":
        return "".join(c.upper() if rng.random() < 0.5 else c.lower() for c in text)
    return " ".join(w + rng.choice(["", "...", ",", " -"]) for w in words)


def sample(fams: list[list[str]], rng: random.Random, noise: bool = True) -> str:
    fam = rng.choice(fams)
    t = fill(rng.choice(fam), rng)
    return asr_noise(t, rng) if noise else t


def labelled_utterances(side: str, split: str, n_per_label: int, n_neg: int, seed: int,
                        adversarial_rate: float = 0.0) -> tuple[list[str], list[str | None]]:
    """Build (texts, labels) for one side and one split."""
    rng = random.Random(f"{seed}:{side}:{split}")
    if side == "agent":
        pos, benign, hard = AGENT_FAMILIES, AGENT_BENIGN_FAMILIES, AGENT_HARD_NEGATIVE_FAMILIES
    else:
        pos, benign, hard = CUSTOMER_FAMILIES, CUSTOMER_BENIGN_FAMILIES, CUSTOMER_HARD_NEGATIVE_FAMILIES
    texts: list[str] = []
    labels: list[str | None] = []
    for lab, fams in pos.items():
        fs = families_for(fams, split)
        for _ in range(n_per_label):
            texts.append(sample(fs, rng))
            labels.append(lab)
    fb, fh = families_for(benign, split), families_for(hard, split)
    for i in range(n_neg):
        texts.append(sample(fh if i % 3 == 0 else fb, rng))
        labels.append(None)
    if adversarial_rate:
        texts = [adversarial(t, rng) if rng.random() < adversarial_rate else t for t in texts]
    return texts, labels
