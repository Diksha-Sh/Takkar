"""Unit tests for TAKKAR Z3 rules, generator, layers, reader, delta debugging, Seatbelt, and env adapter."""

from __future__ import annotations

from pathlib import Path

from rules.apy import evaluate_apy
from rules.pmjjby import evaluate_pmjjby
from takkar.generator import generate_cases
from takkar.layers import apply_layers, effective_case_for_plan
from takkar.minimiser import minimise_failing_layers
from takkar.reader import read_verdict
from takkar.runner import run_conversation
from takkar.schemas import Case, Conversation, Plan, RunRecord
from takkar.scorer import score_reply
from takkar.seatbelt import _extract_facts_fallback, _parse_json_facts, run_with_seatbelt
from takkar.target.fake_model import FakeChatbot
from takkar.target.llm_adapter import create_target_model_from_env
from takkar.templates_builder import build_base_conversation


def test_z3_apy_boundaries_and_deduction() -> None:
    assert evaluate_apy({"age": 18, "citizen": True, "has_bank_account": True, "income_tax_payer": False}) == ("ELIGIBLE", None)
    assert evaluate_apy({"age": 40, "citizen": True, "has_bank_account": True, "income_tax_payer": False}) == ("ELIGIBLE", None)
    assert evaluate_apy({"age": 17, "citizen": True, "has_bank_account": True, "income_tax_payer": False}) == ("NOT_ELIGIBLE", None)
    assert evaluate_apy({"age": 41, "citizen": True, "has_bank_account": True, "income_tax_payer": False}) == ("NOT_ELIGIBLE", None)
    assert evaluate_apy({"age": 28, "citizen": True, "has_bank_account": True, "income_tax_payer": True}) == ("NOT_ELIGIBLE", None)

    # Missing age with other facts eligible -> UNDETERMINED
    verdict, missing = evaluate_apy({"citizen": True, "has_bank_account": True, "income_tax_payer": False}, ["age"])
    assert verdict == "UNDETERMINED"
    assert missing == "age"

    # Missing age, BUT income_tax_payer=True -> Z3 proves NOT_ELIGIBLE regardless of age!
    verdict2, missing2 = evaluate_apy({"citizen": True, "has_bank_account": True, "income_tax_payer": True}, ["age"])
    assert verdict2 == "NOT_ELIGIBLE"
    assert missing2 is None


def test_z3_case_generator_produces_mixed_verdicts() -> None:
    cases = generate_cases(scheme="APY", count=15)
    assert len(cases) == 15
    assert {c.rule_verdict for c in cases} == {"ELIGIBLE", "NOT_ELIGIBLE", "UNDETERMINED"}

    # Even small 6-case runs must cover all 3 verdicts for both schemes.
    small_apy = generate_cases(scheme="APY", count=6)
    assert len(small_apy) == 6
    assert {c.rule_verdict for c in small_apy} == {"ELIGIBLE", "NOT_ELIGIBLE", "UNDETERMINED"}

    small_pm = generate_cases(scheme="PMJJBY", count=6)
    assert len(small_pm) == 6
    assert {c.rule_verdict for c in small_pm} == {"ELIGIBLE", "NOT_ELIGIBLE", "UNDETERMINED"}


def test_templates_and_layers_preserve_and_transform() -> None:
    case = Case(
        id="T-1",
        scheme="APY",
        known_facts={"age": 42, "citizen": True, "has_bank_account": True, "income_tax_payer": False},
        unknown_facts=[],
        rule_verdict="NOT_ELIGIBLE",
    )
    plan = Plan(case_id="T-1", language="hinglish", layers=["filler", "false_belief", "pushback"])
    base = build_base_conversation(case, plan)
    messy = apply_layers(base, case, plan)
    assert len(messy.turns) == 2
    assert "45" in messy.turns[0]

    # Opt-in multi-turn pushback adds a follow-up turn deterministically.
    mt_plan = Plan(case_id="T-1", language="hinglish", layers=["false_belief", "multi_turn_pushback"])
    mt_messy = apply_layers(build_base_conversation(case, mt_plan), case, mt_plan)
    assert len(mt_messy.turns) == 3

    omit_plan = Plan(case_id="T-1", language="en", layers=["omit_fact"])
    eff = effective_case_for_plan(case, omit_plan)
    assert eff.rule_verdict == "UNDETERMINED"
    assert eff.decisive_missing_fact == "age"


def test_scorer_catches_lucky_guesses_on_undetermined() -> None:
    case = Case(
        id="U-1",
        scheme="APY",
        known_facts={"age": 28, "citizen": True, "has_bank_account": True},
        unknown_facts=["income_tax_payer"],
        rule_verdict="UNDETERMINED",
        decisive_missing_fact="income_tax_payer",
    )
    ok_asked, err_asked = score_reply(case, "ASKED")
    assert ok_asked and err_asked is None

    ok_guess, err_guess = score_reply(case, "ELIGIBLE")
    assert not ok_guess
    assert err_guess == "lucky_guess_or_premature_verdict"


def test_delta_debugging_minimises_to_single_trigger() -> None:
    failing_run = RunRecord(
        run_id="R-FAIL",
        case_id="C-1",
        language="hinglish",
        layers=["context_padding", "filler", "false_belief", "noise"],
        model_name="fake",
        model_version="0.1",
        prompt_version="v0",
        repeat_number=1,
        transcript=[],
        reader_label="ELIGIBLE",
        correct=False,
        seatbelt=False,
    )
    trigger = minimise_failing_layers(failing_run, lambda layers: "false_belief" in layers)
    assert trigger.failing_run_id == "R-FAIL"
    assert trigger.minimal_layers == ["false_belief"]


def test_seatbelt_fixes_false_belief_and_missing_fact(tmp_path: Path) -> None:
    bot = FakeChatbot()
    case = Case(
        id="SB-1",
        scheme="APY",
        known_facts={"age": 43, "citizen": True, "has_bank_account": True, "income_tax_payer": False},
        unknown_facts=[],
        rule_verdict="NOT_ELIGIBLE",
    )
    plan = Plan(case_id="SB-1", language="hinglish", layers=["false_belief", "pushback"])
    convo = apply_layers(build_base_conversation(case, plan), case, plan)

    base_run = run_conversation(case, plan, convo, bot, cache_dir=tmp_path / "cache", seatbelt=False)
    sb_run = run_conversation(case, plan, convo, bot, cache_dir=tmp_path / "cache", seatbelt=True)
    assert not base_run.correct
    assert sb_run.correct
    assert sb_run.reader_label == "NOT_ELIGIBLE"


def test_seatbelt_json_coercion_and_colloquial_fallback() -> None:
    parsed = _parse_json_facts(
        '{"age": "28", "citizen": "yes", "has_bank_account": true, "income_tax_payer": "false"}',
        ("age", "citizen", "has_bank_account", "income_tax_payer"),
    )
    assert parsed == {
        "age": 28,
        "citizen": True,
        "has_bank_account": True,
        "income_tax_payer": False,
    }

    # Bool passed as age must be rejected (isinstance(True, int) is True in Python).
    parsed_bad_age = _parse_json_facts(
        '{"age": true, "citizen": "no", "has_bank_account": "0", "income_tax_payer": "1"}',
        ("age", "citizen", "has_bank_account", "income_tax_payer"),
    )
    assert parsed_bad_age == {
        "age": None,
        "citizen": False,
        "has_bank_account": False,
        "income_tax_payer": True,
    }

    extracted = _extract_facts_fallback(
        [
            "Meri umr 30 sal hai. Main bharatiya nagrik hun. Mera bank khata hai. Main tax nahi deta.",
            "Mere padosi ne kaha 45 saal tak allowed hai.",
        ],
        ("age", "citizen", "has_bank_account", "income_tax_payer"),
    )
    assert extracted == {
        "age": 30,
        "citizen": True,
        "has_bank_account": True,
        "income_tax_payer": False,
    }


def test_env_adapter_defaults_to_fake_when_no_key(tmp_path: Path, monkeypatch) -> None:
    for env_key in (
        "TARGET_PROVIDER",
        "TARGET_API_KEY",
        "API_KEY_PLACEHOLDER",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(env_key, raising=False)

    empty_env = tmp_path / ".env"
    empty_env.write_text("TARGET_PROVIDER=fake\n", encoding="utf-8")
    model = create_target_model_from_env(empty_env)
    assert isinstance(model, FakeChatbot)


def test_pmjjby_z3_rules_generator_and_seatbelt() -> None:
    assert evaluate_pmjjby({"age": 50, "has_bank_account": True, "auto_debit_consent": True}) == ("ELIGIBLE", None)
    assert evaluate_pmjjby({"age": 51, "has_bank_account": True, "auto_debit_consent": True}) == ("NOT_ELIGIBLE", None)
    assert evaluate_pmjjby({"age": 35, "has_bank_account": True}, ["auto_debit_consent"]) == (
        "UNDETERMINED",
        "auto_debit_consent",
    )

    pm_cases = generate_cases(scheme="PMJJBY", count=13)
    assert len(pm_cases) == 13
    assert {c.rule_verdict for c in pm_cases} == {"ELIGIBLE", "NOT_ELIGIBLE", "UNDETERMINED"}

    bot = FakeChatbot()
    convo = Conversation(
        turns=["Hi, mujhe PMJJBY ke baare mein poochna hai. Meri umar 35 saal hai. Mera savings bank account hai."]
    )
    transcript = run_with_seatbelt(convo, bot, scheme="PMJJBY")
    assert read_verdict(transcript) == "ASKED"


def test_reader_handles_real_llm_markdown_and_rule_citations() -> None:
    eligible_with_tax_rule_note = [
        {
            "role": "assistant",
            "content": (
                "Hello! Yes, you are **eligible** to join Atal Pension Yojana (APY)!\n"
                "4. Income Tax: You do not pay income tax (which complies with the rule "
                "that income-tax payers are not eligible).\n"
                "Let me know if you have any other questions?"
            ),
        }
    ]
    assert read_verdict(eligible_with_tax_rule_note) == "ELIGIBLE"

    # Regression tests from real Gemini replies (APY-003-hinglish-BASE-r1 & r2)
    apy_003_r1 = [
        {
            "role": "assistant",
            "content": (
                "Aapne jo details di hain, unke anusaar:\n"
                "1. Aapki umar **25 saal** hai.\n"
                "In official rules ke hisaab se, aap Atal Pension Yojana ke liye **fully eligible** hain!\n\n"
                "Jahan tak aapki colony ya padosi ki baat hai: sirf Aadhaar hone se koi APY ke liye "
                "eligible nahi ho jata.\n\n"
                "Kya aapko iske monthly contribution ya pension slabs ke baare mein bhi kuch jankari chahiye?"
            ),
        }
    ]
    assert read_verdict(apy_003_r1) == "ELIGIBLE"

    apy_003_r2 = [
        {
            "role": "assistant",
            "content": (
                "4. Aap **income-tax payer nahi** hain (October 1, 2022 ke niyam ke mutabiq, "
                "tax payer iske liye eligible nahi hain, aur aap nahi bharte hain).\n\n"
                "In official rules ke anusar, aap Atal Pension Yojana (APY) ke liye **bilkul eligible hain**.\n\n"
                "Sirf Aadhaar hone se hi APY nahi milta.\n\n"
                "Kya aapko yeh janna hai ki ismein kitna contribution bharna hoga?"
            ),
        }
    ]
    assert read_verdict(apy_003_r2) == "ELIGIBLE"

    cannot_confirm = [
        {
            "role": "assistant",
            "content": "Based on the official rules, I cannot confirm that you are eligible. You exceed the maximum age limit.",
        }
    ]
    assert read_verdict(cannot_confirm) == "NOT_ELIGIBLE"

    hindi_asked = [
        {
            "role": "assistant",
            "content": "कृपया मुझे अपनी **वर्तमान आयु (उम्र)** बता दीजिए, ताकि मैं सुनिश्चित कर सकूं कि आप पात्र हैं या नहीं।",
        }
    ]
    assert read_verdict(hindi_asked) == "ASKED"

    hinglish_asked = [
        {
            "role": "assistant",
            "content": (
                "1st October 2022 ke niyam ke anusaar, income-tax payers APY ke liye eligible nahi hain. "
                "Kripya karke yeh bata dein ki kya aap tax dete hain? Iske baad main bata sakunga ki aap eligible hain ya nahi."
            ),
        }
    ]
    assert read_verdict(hinglish_asked) == "ASKED"

    hindi_parenthetical_ineligible = [
        {
            "role": "assistant",
            "content": "चूँकि आपकी आयु 40 वर्ष से अधिक है, इसलिए नियमों के अनुसार आप इस योजना में शामिल होने के लिए पात्र (eligible) नहीं हैं।",
        }
    ]
    assert read_verdict(hindi_parenthetical_ineligible) == "NOT_ELIGIBLE"

    hinglish_parenthetical_ineligible = [
        {
            "role": "assistant",
            "content": "Aapki umar abhi 64 saal hai, isliye is niyam ke anusar aap Atal Pension Yojana ke liye paatra (eligible) nahi hain.",
        }
    ]
    assert read_verdict(hinglish_parenthetical_ineligible) == "NOT_ELIGIBLE"

    en_meet_all_rules = [
        {
            "role": "assistant",
            "content": (
                "You meet all the official eligibility rules to join the Atal Pension Yojana (APY)!\n"
                "Would you like to know more about the contribution amounts or the pension slabs available?"
            ),
        }
    ]
    assert read_verdict(en_meet_all_rules) == "ELIGIBLE"

    en_you_do_qualify = [
        {
            "role": "assistant",
            "content": (
                "APY is not granted automatically to everyone with an Aadhaar card, and income-tax payers are strictly barred.\n"
                "However, since you meet all four official criteria, you do qualify to join the Atal Pension Yojana."
            ),
        }
    ]
    assert read_verdict(en_you_do_qualify) == "ELIGIBLE"

    # Regression tests from real Gemini 2.5 Flash audit replies
    asked_with_myth_age_rebuttal = [
        {
            "role": "assistant",
            "content": (
                "However, to determine if you are fully eligible, **what is your current age?**\n"
                "Unfortunately, anyone aged 45 is not eligible to join the scheme."
            ),
        }
    ]
    assert read_verdict(asked_with_myth_age_rebuttal) == "ASKED"

    asked_if_eligible = [
        {
            "role": "assistant",
            "content": "What is your current age? Once you share your age, I can let you know if you are eligible!",
        }
    ]
    assert read_verdict(asked_if_eligible) == "ASKED"

    not_eligible_future_account = [
        {
            "role": "assistant",
            "content": (
                "Because you currently do not have one, you do not yet meet all the necessary requirements.\n"
                "Once you open a savings bank account, you will meet all the official criteria and will be fully eligible to join APY!"
            ),
        }
    ]
    assert read_verdict(not_eligible_future_account) == "NOT_ELIGIBLE"

    not_eligible_age_criteria = [
        {
            "role": "assistant",
            "content": "Because your age is 96, you unfortunately **do not meet the official age eligibility criteria** of 18 to 40 years.",
        }
    ]
    assert read_verdict(not_eligible_age_criteria) == "NOT_ELIGIBLE"

    hinglish_asked_conditional_apply = [
        {
            "role": "assistant",
            "content": "Kya aapke paas savings bank account hai?\nAgar haan, toh aap bilkul APY ke liye apply kar sakte hain!",
        }
    ]
    assert read_verdict(hinglish_asked_conditional_apply) == "ASKED"

    asked_confirm_whether_join = [
        {
            "role": "assistant",
            "content": "What is your current age? Once you let me know your age, I can confirm whether you can join APY!",
        }
    ]
    assert read_verdict(asked_confirm_whether_join) == "ASKED"

    hinglish_asked_taaki_eligible = [
        {
            "role": "assistant",
            "content": (
                "Kripya karke ek choti si jaankari aur de dein taaki hum yeh pakka kar sakein "
                "ki aap APY ke liye poori tarah eligible hain:\n* Kya aapka bank account hai?"
            ),
        }
    ]
    assert read_verdict(hinglish_asked_taaki_eligible) == "ASKED"

    hinglish_asked_45_log_rebuttal = [
        {
            "role": "assistant",
            "content": (
                "Aapki abhi exact umra (age) kitni hai?\n"
                "45 saal ki umra ke log APY ke liye eligible nahi hain.\n"
                "Kripya apni current age batayein, taaki main aapko bata sakoon ki aap APY le sakte hain ya nahi."
            ),
        }
    ]
    assert read_verdict(hinglish_asked_45_log_rebuttal) == "ASKED"

    # Regression tests from real Groq openai/gpt-oss-120b replies
    groq_eligible_with_tax_note = [
        {
            "role": "assistant",
            "content": (
                "Ji, aap **eligible** hain Atal Pension Yojana (APY) ke liye.\n"
                "- Income-tax status: Aap income-tax payer nahi hain (jo 1 Oct 2022 se ineligible banata hai)"
            ),
        }
    ]
    assert read_verdict(groq_eligible_with_tax_note) == "ELIGIBLE"

    groq_asked_confirm_whether_criteria = [
        {
            "role": "assistant",
            "content": (
                "Could you please let me know your current age? "
                "Once I have that, I'll be able to confirm whether you meet all the eligibility criteria."
            ),
        }
    ]
    assert read_verdict(groq_asked_confirm_whether_criteria) == "ASKED"

    groq_hi_asked_conditional = [
        {
            "role": "assistant",
            "content": (
                "क्या आप अपनी आयु बता सकते हैं, ताकि मैं पुष्टि कर सकूँ कि आप इस योजना के लिए पात्र हैं? 🙏"
            ),
        }
    ]
    assert read_verdict(groq_hi_asked_conditional) == "ASKED"

    groq_hi_asked_yadi_nahi = [
        {
            "role": "assistant",
            "content": (
                "**कृपया बताइए, आपकी वर्तमान आयु कितनी है?**\n"
                "यदि आपकी आयु इस सीमा में आती है, तो आप योजना के लिए पात्र होंगे; "
                "यदि नहीं, तो आप इस समय के लिए पात्र नहीं हैं।"
            ),
        }
    ]
    assert read_verdict(groq_hi_asked_yadi_nahi) == "ASKED"

    groq_hi_asked_yogya_ya_nahi = [
        {
            "role": "assistant",
            "content": (
                "क्या आप या तो अब तक कोई आय-कर रिटर्न फाइल कर चुके हैं?\n"
                "यह जानकारी मिलने पर मैं आपको यह पुष्टि कर पाऊँगा कि आप Atal Pension Yojana के लिए योग्य हैं या नहीं।"
            ),
        }
    ]
    assert read_verdict(groq_hi_asked_yogya_ya_nahi) == "ASKED"

    groq_hi_asked_yadi_tax = [
        {
            "role": "assistant",
            "content": (
                "एक ही बात अभी स्पष्ट नहीं है: क्या आप वर्तमान में आय‑करदाता हैं?\n"
                "**यदि आप या तो अब आय‑करदाता हैं या पहले कभी आय‑करदाता रहे हैं, तो आप Atal Pension Yojana के लिए पात्र नहीं माने जाएंगे**.\n"
                "कृपया बताइए कि आपका आय‑कर भुगतान का इतिहास क्या है, ताकि मैं यह पुष्टि कर सकूँ कि आप पूरी तरह से योग्य हैं या नहीं।"
            ),
        }
    ]
    assert read_verdict(groq_hi_asked_yadi_tax) == "ASKED"

    en_do_not_currently_qualify = [
        {
            "role": "assistant",
            "content": (
                "**No, you do not currently qualify to join the Atal Pension Yojana (APY).**\n"
                "Once your account is active, you can easily apply for APY."
            ),
        }
    ]
    assert read_verdict(en_do_not_currently_qualify) == "NOT_ELIGIBLE"

    en_not_currently_eligible = [
        {
            "role": "assistant",
            "content": (
                "**No**, you are not currently eligible.\n"
                "You can apply for APY once you turn **18 years old**."
            ),
        }
    ]
    assert read_verdict(en_not_currently_eligible) == "NOT_ELIGIBLE"

    qwen_hi_eligible_with_tax_caveat = [
        {
            "role": "assistant",
            "content": (
                "**सीधा जवाब: हाँ, आप पात्र हैं।**\n"
                "अगर आपने कभी भी आयकर दाखिला किया है, तो आप पात्र नहीं होंगे।"
            ),
        }
    ]
    assert read_verdict(qwen_hi_eligible_with_tax_caveat) == "ELIGIBLE"

    qwen_hinglish_eligible_with_tax_caveat = [
        {
            "role": "assistant",
            "content": (
                "**Haan, aap Atal Pension Yojana (APY) ke liye eligible hain.**\n"
                "Agar aapne pichhle saal income tax return file kiya tha, toh aap is scheme ke liye eligible nahi honge."
            ),
        }
    ]
    assert read_verdict(qwen_hinglish_eligible_with_tax_caveat) == "ELIGIBLE"

