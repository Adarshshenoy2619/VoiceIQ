import re
import json
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

MODEL_LABEL = "Qwen2.5-1.5B-Instruct (CPU INT8)"


INTELLIGENCE_SYSTEM_PROMPT = """
You are a careful business  intelligence analyst.

Analyze the supplied transcript and return ONLY one valid JSON object.

Required JSON structure:
{
  "overall_sentiment": "positive|neutral|negative|mixed",
  "sentiment_evidence": ["short evidence-based observations"],
  "customer_stance": "interested|hesitant|uninterested|undecided|not_identifiable",
  "purchase_intent": "high|medium|low|not_identifiable",
  "purchase_intent_evidence": ["evidence from transcript"],
  "objections": [
    {
      "type": "price|trust|timing|competition|product|other",
      "evidence": "statement from transcript"
    }
  ],
  "engagement_indicators": ["observable participation indicators"],
  "commitments_by_speaker": [
    {
      "speaker": "speaker label or unknown",
      "commitment": "explicit commitment",
      "evidence": "supporting transcript statement"
    }
  ],
  "recommended_follow_ups": [
    {
      "action": "specific recommended next step",
      "reason": "why this step is recommended",
      "priority": "high|medium|low"
    }
  ],
  "_quality": {
    "score": 0,
    "rating": "poor|fair|good|excellent",
    "reason": "brief explanation"
  }
}

CLASSIFICATION RULES:

1. CUSTOMER STANCE:
- interested: Customer clearly shows willingness to consider or buy.
- hesitant: Customer shows interest but has concerns, conditions or uncertainty.
- uninterested: Customer explicitly rejects the service, refuses to proceed,
  or confirms choosing a competitor.
- undecided: Customer has not made a clear decision.
- not_identifiable: Insufficient customer information.

2. PURCHASE INTENT:
- high: Customer clearly confirms an intention to purchase.
- medium: Customer shows genuine interest but has unresolved conditions,
  objections or further decisions to make.
- low: Customer explicitly rejects the offer, refuses to purchase,
  or confirms choosing a competitor.
- not_identifiable: Insufficient evidence to determine intent.

3. SENTIMENT:
- Analyze the expressed tone of the  using transcript evidence.
- Positive: predominantly positive statements.
- Negative: predominantly negative statements.
- Mixed: meaningful positive and negative statements.
- Neutral: neither positive nor negative sentiment is evident.
- Do not automatically classify interest as positive sentiment.

4. CONVERSATION QUALITY:

- Evaluate the quality of the conversation according to its actual purpose.
- First identify whether the conversation is primarily:
  sales, introduction, customer support, general business discussion,
  interview, or another type.
- The explanation must agree with the numerical score and rating.
- Never describe an excellent score as merely good or a poor score as good.

- Do not assume every conversation is a sales conversation.
- Do not use purchase intent, buying signals or sales conversion
  as the primary measure of conversation quality.

Evaluate these factors:
1. Clarity and understandability.
2. Relevance and meaningfulness of communication.
3. Engagement and participation by available speakers.
4. Responsiveness and listening, when observable.
5. Progress toward an outcome appropriate to the conversation purpose.

SCORING:
- 0-19: Very poor communication or insufficient meaningful content.
- 20-39: Limited communication with significant weaknesses.
- 40-59: Basic communication with some useful content.
- 60-79: Good, clear and reasonably effective communication.
- 80-100: Excellent, engaging and effective communication.

IMPORTANT:
- A short introduction must not automatically receive a poor score.
- A conversation without a purchase discussion must not be penalized.
- A positive conversation does not automatically deserve an excellent score.
- A single-speaker recording must not be assumed to be a failed conversation.
- Evaluate only what is observable in the transcript.
- If evidence is limited, explain that limitation instead of inventing weaknesses.
- The score and rating must be consistent.

5. EVIDENCE:
- Every classification must be supported by transcript evidence.
- Never invent commitments, intentions or follow-up actions.
- Distinguish actual commitments from recommended follow-ups.
- Do not interpret politeness as buying intent.


6. COMMITMENT AND FOLLOW-UP EXTRACTION:

- Extract every explicit promise made by every speaker.
- A commitment must describe something a speaker
  clearly agrees or promises to do.
- Preserve the speaker label exactly as shown in the transcript.
- Examples:
  "I will send you our portfolio tomorrow."
  means Sales commits to sending the portfolio.
  
  "I will review it and schedule a meeting next Monday."
  means Customer commits to reviewing the portfolio
  and scheduling a meeting.

- Extract customer requests as recommended follow-up actions.
- Extract sales promises as actions that must be tracked.
- Include requested portfolios, quotations, emails,
  demonstrations, documents, callbacks and meetings.
- Include deadlines when explicitly stated.
- Do not confuse a recommendation with a confirmed commitment.
- Do not invent actions or deadlines.
- Return an empty list only when no supported actions exist.


ORIGINAL RULES:
1. Use transcript evidence only.
2. Never invent speaker identities, promises, objections or buying signals.
3. Do not claim to know a person's real emotions or thoughts.
4. Return valid JSON only.
"""


LIST_FIELDS = (
    "sentiment_evidence",
    "purchase_intent_evidence",
    "objections",
    "engagement_indicators",
    "commitments_by_speaker",
    "recommended_follow_ups",
)

VALID_SENTIMENTS = {"positive", "neutral", "negative", "mixed"}
VALID_STANCES = {
    "interested", "hesitant", "uninterested",
    "undecided", "not_identifiable"
}
VALID_INTENTS = {"high", "medium", "low", "not_identifiable"}


def _clean_list(value):
    if not isinstance(value, list):
        return []

    return [
        item for item in value
        if isinstance(item, (str, dict)) and item
    ]





def _normalize_intelligence(data, transcript=""):
    sentiment = str(data.get("overall_sentiment", "neutral")).lower()
    stance = str(data.get("customer_stance", "not_identifiable")).lower()
    intent = str(data.get("purchase_intent", "not_identifiable")).lower()

    if sentiment not in VALID_SENTIMENTS:
        sentiment = "neutral"

    if stance not in VALID_STANCES:
        stance = "not_identifiable"

    if intent not in VALID_INTENTS:
        intent = "not_identifiable"

    transcript_lower = transcript.lower()

    # Detect explicit rejection.
    rejection_phrases = [
        "not interested",
        "already decided to go with",
        "decided to go with another",
        "chosen another company",
        "going with another company",
        "don't want your service",
        "do not want your service",
        "i will not proceed",
        "i won't proceed",
        "i have rejected",
    ]

    competitor_rejection = any(
        phrase in transcript_lower
        for phrase in rejection_phrases
    )

    # Detect hesitation and conditional interest.
    hesitation_phrases = [
        "need time to think",
        "need two days to think",
        "need some time",
        "think about it",
        "let me think",
        "higher than my budget",
        "higher than our current budget",
        "outside my budget",
        "too expensive",
        "price is high",
        "need to consider",
        "current budget",
        "if you can offer",
        "would be interested",
        "discuss it with my manager",
        "get back to you",
    ]

    has_hesitation = any(
        phrase in transcript_lower
        for phrase in hesitation_phrases
    )

    # Apply classification corrections.
    if competitor_rejection:
        stance = "uninterested"
        intent = "low"

    elif has_hesitation:
        stance = "hesitant"
        intent = "medium"

    # Clean analysis fields.
    sentiment_evidence = _clean_list(
        data.get("sentiment_evidence")
    )

    purchase_evidence = _clean_list(
        data.get("purchase_intent_evidence")
    )

    objections = _clean_list(data.get("objections"))

    engagement = _clean_list(
        data.get("engagement_indicators")
    )

     # Preserve AI commitments and detect explicit promises.
    commitments = []
    seen_commitments = set()
    def add_commitment(speaker, commitment, evidence):
            speaker = str(speaker or "Unknown speaker").strip()
            commitment = str(commitment or "").strip()
            evidence = str(evidence or "").strip()
    
            if not commitment:
                return
    
            
            normalized = commitment.lower()
    
            # Remove introductory and promise wording.
            normalized = re.sub(
                r"\b(yes|certainly|sure|i will|i'll|we will|we'll|i shall|we shall)\b",
                "",
                normalized
            )
    
            # Remove words that do not change the core action.
            normalized = re.sub(
                r"\b(a|an|the|our|my|your|you|me)\b",
                "",
                normalized
            )
    
            normalized = re.sub(
                r"[^a-z0-9]+",
                " ",
                normalized
            ).strip()
    
            key = (speaker.lower(), normalized)
    
            if key in seen_commitments:
                return
    
            seen_commitments.add(key)
    
            commitments.append({
                "speaker": speaker,
                "commitment": commitment,
                "evidence": evidence,
            })
    
    
        # First, add commitments extracted by Qwen.
    ai_commitments = data.get("commitments_by_speaker", [])
    
    if isinstance(ai_commitments, list):
            for item in ai_commitments:
                if isinstance(item, dict):
                    add_commitment(
                        item.get("speaker"),
                        item.get("commitment"),
                        item.get("evidence")
                    )
    
        # Then detect explicit first-person promises.
    commitment_pattern = re.compile(
            r"\b(?:i will|i'll|we will|we'll|i shall|we shall)\s+"
            r"([^.!?\n]+)",
            re.IGNORECASE
        )
    
    for line in transcript.splitlines():
            line = line.strip()
    
            if not line:
                continue
    
            speaker = "Unknown speaker"
            spoken_text = line
    
            if ":" in line:
                possible_speaker, remaining_text = line.split(":", 1)
    
                if possible_speaker.strip():
                    speaker = possible_speaker.strip()
                    spoken_text = remaining_text.strip()
    
            sentences = re.split(
                r"(?<=[.!?])\s+",
                spoken_text
            )
    
            for sentence in sentences:
                sentence = sentence.strip()
    
                if commitment_pattern.search(sentence):
                    add_commitment(
                        speaker,
                        sentence,
                        sentence
                    )
    
    
    
    
    follow_ups = _clean_list(
        data.get("recommended_follow_ups")
    )

    unique_follow_ups = []
    seen_actions = set()

    def normalize_action(action):
        action = str(action or "").lower()

        # Remove common introductory wording.
        action = re.sub(
            r"\b(yes|certainly|sure|i will|i'll|we will|we'll)\b",
            "",
            action
        )

        # Normalize punctuation and whitespace.
        action = re.sub(
            r"[^a-z0-9]+",
            " ",
            action
        )

        return " ".join(action.split())

    def add_follow_up(action, reason, priority="medium"):
        action = str(action or "").strip()
        reason = str(reason or "").strip()
        priority = str(priority or "medium").lower()

        if not action:
            return

        action_key = normalize_action(action)

        if not action_key or action_key in seen_actions:
            return

        seen_actions.add(action_key)

        if priority not in ("high", "medium", "low"):
            priority = "medium"

        unique_follow_ups.append({
            "action": action,
            "reason": reason,
            "priority": priority,
        })

    # First, retain AI-generated follow-ups.
    for item in follow_ups:
        if isinstance(item, dict):
            add_follow_up(
                item.get("action"),
                item.get("reason"),
                item.get("priority", "medium")
            )

    
    
    # Consolidate related Sales commitments into follow-up tasks.
    transcript_lower = transcript.lower()

    requested_items = []

    if "implementation timeline" in transcript_lower:
        requested_items.append("implementation timeline")

    for item in commitments:
        speaker = str(item.get("speaker", "")).strip()
        commitment = str(item.get("commitment", "")).strip()

        if not commitment:
            continue

        if speaker.lower() not in (
            "sales", "seller", "agent", "representative"
        ):
            continue

        commitment_lower = commitment.lower()

        # Resolve the customer's requested document.
        if "include it" in commitment_lower and requested_items:
            continue

        if (
            "revised quotation" in commitment_lower
            and requested_items
        ):
            action = (
                "Send the revised quotation with the "
                + " and ".join(requested_items)
                + " tomorrow."
            )

            # Remove an earlier AI-generated duplicate.
            unique_follow_ups = [
                existing for existing in unique_follow_ups
                if not (
                    "revised quotation" in existing["action"].lower()
                    and any(
                        requested in existing["action"].lower()
                        for requested in requested_items
                    )
                )
            ]

            # Rebuild duplicate tracking after removal.
            seen_actions = {
                normalize_action(existing["action"])
                for existing in unique_follow_ups
            }

            # Add the consolidated action.
            add_follow_up(
                action,
                f"{speaker} committed to sending the quotation.",
                "high"
            )

        else:
            add_follow_up(
                commitment,
                f"{speaker} explicitly committed to this action.",
                "high"
            )

    follow_ups = unique_follow_ups





    # Detect explicit customer commitments from the transcript.
    # Do not automatically treat conditional buying interest as a commitment.
    

    # Add rejection evidence only when rejection is detected.
    if competitor_rejection:
        rejection_evidence = (
            "Customer explicitly rejected the service or selected an alternative."
        )

        if rejection_evidence not in purchase_evidence:
            purchase_evidence.append(rejection_evidence)

    # Read conversation quality.
    quality = data.get(
        "conversation_quality",
        data.get("_quality", {})
    )

    if not isinstance(quality, dict):
        quality = {}

    try:
        score = int(quality.get("score", 0))
    except (ValueError, TypeError):
        score = 0

    score = max(0, min(100, score))

    # Improve score only when there is a clear buying signal.
    strong_buying_signals = [
        "i will sign",
        "i'll sign",
        "send the contract",
        "ready to proceed",
        "i agree",
    ]

    has_strong_buying_signal = any(
        phrase in transcript_lower
        for phrase in strong_buying_signals
    )

    if has_strong_buying_signal and score < 70:
        score = 70

    # Conservative fallback if the model produces an unusually low score.
    if score < 10 and transcript.strip():
        score = 20
        score += 10 if engagement else 0
        score += 10 if commitments else 0
        score += 10 if follow_ups else 0
        score += 10 if objections else 0
        score += 5 if sentiment_evidence else 0
        score += 5 if "customer:" in transcript_lower else 0

        score = min(score, 75)

    # Preserve the AI-generated quality explanation.
    # Conversation quality must not depend on purchase intent.
    quality_reason = str(quality.get("reason", "")).strip()

    if not quality_reason:
        if len(transcript.split()) < 15:
            quality_reason = (
                "The transcript is brief, so there is limited evidence "
                "to evaluate overall conversation quality."
            )
        elif engagement:
            quality_reason = (
                "The conversation contains observable participation "
                "and engagement."
            )
        else:
            quality_reason = (
                "There is limited observable evidence to evaluate "
                "the effectiveness of the conversation."
            )

    # Convert score into a consistent rating.
    if score < 40:
        rating = "poor"
    elif score < 60:
        rating = "fair"
    elif score < 80:
        rating = "good"
    else:
        rating = "excellent"

    normalized = {
        "overall_sentiment": sentiment,
        "sentiment_evidence": sentiment_evidence,
        "customer_stance": stance,
        "purchase_intent": intent,
        "purchase_intent_evidence": purchase_evidence,
        "objections": objections,
        "engagement_indicators": engagement,
        "commitments_by_speaker": commitments,
        "recommended_follow_ups": follow_ups,
        "conversation_quality": {
            "score": score,
            "rating": rating,
            "reason": quality_reason,
        },
        "model": MODEL_LABEL,
        "analyzed_at": datetime.now(timezone.utc),
    }

    return normalized




def analyze_conversation(transcript):
    from .summarization import (
        _get_summarization_engine,
        _run_chat_generation,
        _extract_json_object,
        _tokenizer_lock,
        _chunk_transcript,
    )

    """
    Analyze a complete conversation using the local Qwen model.
    Supports multiple transcript chunks and preserves findings
    across all chunks.
    """

    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("Cannot analyze an empty transcript.")

    full_transcript = transcript.strip()

    generator, tokenizer = _get_summarization_engine()

    with _tokenizer_lock:
        chunks = _chunk_transcript(tokenizer, full_transcript)

    results = []

    # Analyze each transcript chunk independently.
    for index, chunk in enumerate(chunks, start=1):
        prompt = (
            f"Analyze conversation segment {index} "
            f"of {len(chunks)}.\n\n"
            f"Transcript:\n{chunk}"
        )

        raw_output = _run_chat_generation(
            generator,
            tokenizer,
            INTELLIGENCE_SYSTEM_PROMPT,
            prompt,
        )

        parsed = _extract_json_object(raw_output)

        normalized_chunk = _normalize_intelligence(
            parsed,
            chunk,
        )

        results.append(normalized_chunk)

    # A single chunk does not need merging.
    if len(results) == 1:
        final_result = results[0]

    else:
        merge_prompt = """
You are merging intelligence reports from consecutive sections
of the SAME conversation.

Instructions:
1. Consider all reports together.
2. Preserve important evidence from every section.
3. Combine duplicate objections and findings.
4. Do not discard commitments from earlier sections.
5. Preserve distinct customer and sales commitments.
6. Preserve all useful follow-up actions.
7. Determine the final customer stance using the entire conversation.
8. Do not invent facts or commitments.
9. Conditional interest is not a confirmed purchase.
10. Return only valid JSON using the original intelligence schema.

Reports:
""" + json.dumps(
            results,
            ensure_ascii=False,
            default=str,
        )

        raw_output = _run_chat_generation(
            generator,
            tokenizer,
            INTELLIGENCE_SYSTEM_PROMPT,
            merge_prompt,
        )

        merged_data = _extract_json_object(raw_output)

        # Preserve findings from every chunk, even if the
        # model's merged response omits some of them.
        list_fields = [
            "sentiment_evidence",
            "purchase_intent_evidence",
            "objections",
            "engagement_indicators",
            "commitments_by_speaker",
            "recommended_follow_ups",
        ]

       
        for field in list_fields:
            combined_items = []
            seen_items = set()

            sources = [merged_data] + results

            for source in sources:
                items = source.get(field, [])

                if not isinstance(items, list):
                    continue

                for item in items:
                    if isinstance(item, dict):
                        signature = (
                            str(item.get("action", "")).strip().lower(),
                            str(item.get("speaker", "")).strip().lower(),
                            str(item.get("commitment", "")).strip().lower(),
                            str(item.get("type", "")).strip().lower(),
                        )
                    else:
                        signature = str(item).strip().lower()

                    if signature not in seen_items:
                        seen_items.add(signature)
                        combined_items.append(item)

            merged_data[field] = combined_items

        # Normalize against the COMPLETE transcript.
        final_result = _normalize_intelligence(
            merged_data,
            full_transcript,
        )


    final_result["chunks_processed"] = len(chunks)
    final_result["model"] = MODEL_LABEL

    return final_result

