
from pypdf import PdfReader

def load_pdf(file_path):

    reader = PdfReader(file_path)

    extracted_text = ""

    for page_number, page in enumerate(reader.pages):

        page_text = page.extract_text() or ""

        extracted_text += page_text + "\n"

    return extracted_text


if __name__ == "__main__":

    text = load_pdf("documents/notes.pdf")

    print(text)
