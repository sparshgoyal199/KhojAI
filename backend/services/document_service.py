from collections import Counter
import logging
from docling.datamodel.document import ConversionResult
from docling_core.types.doc import DocItemLabel, DoclingDocument
from fastapi import UploadFile
import asyncio
from core.profiler import measure_cpu
import modal

parsing_and_embedding_model = modal.Cls.from_name("parsing_and_embedding_generator", "ParsingEmbeddingModel")
log = logging.getLogger(__name__)

@measure_cpu(threshold_ms=30)
def validate_document(doc: ConversionResult):
    header_texts = []
    threshold = 0.08
    min_repeat = 2
    for item, _ in doc.iterate_items():
        if item.label == DocItemLabel.SECTION_HEADER:
            header_texts.append(item.text.strip())

    counts = Counter(header_texts)
    repeating_headers = {text for text, count in counts.items() if count >= min_repeat}
    validate_doc = remove_false_headers_from_doc(doc, repeating_headers, threshold)
    return validate_doc

def is_false_page_header(item, doc, repeating_headers: set, threshold: float = 0.08) -> bool:
    if item.text.strip() in repeating_headers:
        return True
    for prov in item.prov:
        page = doc.pages.get(prov.page_no)
        if page is None:
            continue
        if prov.bbox.t >= page.size.height * (1 - threshold):
            return True
    return False

def remove_false_headers_from_doc(doc, repeating_headers: set, threshold: float = 0.08):
    false_headers = []
    false_header_refs = set()

    for item, _ in doc.iterate_items():
        if item.label == DocItemLabel.SECTION_HEADER:
            if is_false_page_header(item, doc, repeating_headers, threshold):
                false_headers.append(item)
                false_header_refs.add(item.self_ref)
                log.info(f"Flagged for removal → '{item.text.strip()}'")

    if not false_headers:
        log.info("No false headers found to remove.")
        return doc

    for header in false_headers:
        if not header.children:
            continue

    headers_to_delete = [h for h in false_headers if h.self_ref in false_header_refs]
    if headers_to_delete:
        doc.delete_items(node_items=headers_to_delete)

    log.info(f"Successfully removed {len(false_headers)} false header(s) from document.")
    return doc

async def parse_document(file: UploadFile, on_progress=None):
    filename = file.filename
    file_bytes = await file.read()
    if on_progress:
        await on_progress("model", "in_progress", "Connecting to Modal GPU container...")
    modal_obj = parsing_and_embedding_model()
    if on_progress:
        await on_progress("model", "completed", "Model is up")
        await on_progress("parsing", "in_progress", "Parsing document layout and structures...")
    doc_obj = await modal_obj.parsing_pdf.remote.aio(filename, file_bytes)
    docling_doc = doc_obj["docling_document"]
    structured_doc = await asyncio.to_thread(DoclingDocument.model_validate, docling_doc)
    valid_structured_doc = await asyncio.to_thread(validate_document, structured_doc)
    if on_progress:
        await on_progress("parsing", "completed", "Parsing complete")
    return (valid_structured_doc, file_bytes)
