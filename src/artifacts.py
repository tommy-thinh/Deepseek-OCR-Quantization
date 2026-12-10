"""Remove restricted payloads from legacy OCR verification and provenance."""

RAW_OCR_FIELDS = {
    "reference", "prediction", "predictions", "reload_predictions", "transcription", "transcriptions",
    "token_ids", "generated_token_ids", "unmerged_token_ids", "merged_token_ids",
}


def redact_ocr_payload(value):
    if isinstance(value, dict):
        return {key: redact_ocr_payload(item) for key, item in value.items() if key not in RAW_OCR_FIELDS}
    if isinstance(value, list):
        return [redact_ocr_payload(item) for item in value]
    return value
