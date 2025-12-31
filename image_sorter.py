import os
import shutil
from pathlib import Path

from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
import pytesseract


class ImageSorter:
    def __init__(
        self,
        unknown_threshold: float = 0.9,
        text_threshold: int = 80,
        tesseract_lang: str = "eng+rus",
    ):
        """
        unknown_threshold – порог уверенности CLIP (ниже -> 'Непонятные')
        text_threshold   – минимальное кол-во символов текста, чтобы считать документом
        tesseract_lang   – языки OCR для Tesseract, например 'eng+rus'
        """
        print("Загрузка модели CLIP...")
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

        self.unknown_threshold = unknown_threshold
        self.text_threshold = text_threshold
        self.tesseract_lang = tesseract_lang

        print(f"Модель загружена на устройство: {self.device}")
        print(f"Порог уверенности для 'Непонятные': {self.unknown_threshold}")
        print(f"Порог длины текста для 'Документы': {self.text_threshold}")
        print(f"Языки OCR (Tesseract): {self.tesseract_lang}")

        # Расширения
        self.image_extensions = {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".gif",
            ".tiff",
            ".webp",
        }
        self.document_extensions = {
            ".pdf",
            ".doc",
            ".docx",
            ".odt",
            ".rtf",
            ".xls",
            ".xlsx",
            ".ppt",
            ".pptx",
        }

    def estimate_text_amount(self, image: Image.Image) -> int:
        """Оценивает количество текста на изображении (длина строки OCR)."""
        gray = image.convert("L")
        text = pytesseract.image_to_string(gray, lang=self.tesseract_lang)
        return len(text.strip())

    def classify_image(self, image_path: Path):
        """
        Классифицирует изображение как 'document', 'photo' или 'unknown'.

        Возвращает:
            (cls: str, confidence: float, text_len: int)
        """
        try:
            image = Image.open(image_path).convert("RGB")

            # 1) Оценка текста
            text_len = self.estimate_text_amount(image)

            # 2) CLIP
            labels = [
                "a photo of a paper document, page with printed text, invoice, receipt, passport, form, certificate",
                "a photo of a human face, portrait, selfie, headshot, people",
            ]

            inputs = self.processor(
                text=labels,
                images=image,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=1)

            predicted_idx = probs.argmax().item()
            confidence = probs[0][predicted_idx].item()

            # 3) Правило по тексту
            if text_len >= self.text_threshold:
                cls = "document"
                human_readable = "документ (по тексту)"
            else:
                if confidence < self.unknown_threshold:
                    cls = "unknown"
                    human_readable = "непонятное"
                else:
                    if predicted_idx == 0:
                        cls = "document"
                        human_readable = "документ"
                    else:
                        cls = "photo"
                        human_readable = "фото"

            print(
                f"  {os.path.basename(image_path)}: {human_readable} "
                f"(CLIP: {confidence:.2%}, текст: {text_len} символов)"
            )
            return cls, confidence, text_len

        except Exception as e:
            print(f"  Ошибка при обработке {image_path}: {e}")
            return "unknown", 0.0, 0

    def sort_in_single_folder(self, folder: Path):
        """
        Сортирует файлы ТОЛЬКО в этой папке (без рекурсии):
        - изображения -> Фото / Документы / Непонятные (через CLIP+OCR)
        - файлы 'документных' типов -> Документы
        """
        photos_folder = folder / "Фото"
        documents_folder = folder / "Документы"
        unknown_folder = folder / "Непонятные"

        photos_folder.mkdir(exist_ok=True)
        documents_folder.mkdir(exist_ok=True)
        unknown_folder.mkdir(exist_ok=True)

        print(
            f"\nОбработка папки: {folder}\n"
            f"Целевые папки: {photos_folder}, {documents_folder}, {unknown_folder}"
        )

        photos_count = documents_count = unknown_count = 0

        for entry in folder.iterdir():
            # пропускаем наши служебные папки
            if entry.is_dir():
                if entry.name in ("Фото", "Документы", "Непонятные"):
                    continue
                # рекурсию по папкам делаем снаружи
                continue

            suffix = entry.suffix.lower()

            # 1) документные форматы (не картинки)
            if suffix in self.document_extensions:
                dest = documents_folder / entry.name
                shutil.move(str(entry), str(dest))
                documents_count += 1
                print(f"  {entry.name}: документный файл -> 'Документы'")
                continue

            # 2) изображения
            if suffix in self.image_extensions:
                cls, conf, text_len = self.classify_image(entry)

                if cls == "photo":
                    dest = photos_folder / entry.name
                    photos_count += 1
                elif cls == "document":
                    dest = documents_folder / entry.name
                    documents_count += 1
                else:
                    dest = unknown_folder / entry.name
                    unknown_count += 1

                shutil.move(str(entry), str(dest))
                continue

            # 3) Остальные типы файлов пока игнорируем
            print(f"  {entry.name}: неизвестный тип, пропуск")

        print(
            f"\nИтого по папке {folder}:\n"
            f"  Фото: {photos_count}\n"
            f"  Документы: {documents_count}\n"
            f"  Непонятные: {unknown_count}\n"
        )

    def sort_recursive(self, root_folder: str):
        """
        Рекурсивно обходит все подпапки и сортирует содержимое каждой.
        """
        root = Path(root_folder)
        if not root.exists():
            print(f"Ошибка: папка {root_folder} не существует!")
            return

        # обходим все директории (включая корень)
        for current_dir, subdirs, files in os.walk(root):
            current_path = Path(current_dir)

            # защищаемся от повторной обработки наших служебных папок
            if current_path.name in ("Фото", "Документы", "Непонятные"):
                continue

            self.sort_in_single_folder(current_path)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Рекурсивная сортировка изображений и файлов: "
            "Фото / Документы / Непонятные с помощью CLIP и Tesseract‑OCR"
        )
    )
    parser.add_argument(
        "folder",
        type=str,
        help="Путь к корневой папке для сортировки",
    )
    parser.add_argument(
        "--unknown-threshold",
        type=float,
        default=0.9,
        help="Порог уверенности CLIP (0–1) для 'Непонятные'",
    )
    parser.add_argument(
        "--text-threshold",
        type=int,
        default=80,
        help=(
            "Минимальное количество символов текста, "
            "при котором изображение считается документом"
        ),
    )
    parser.add_argument(
        "--tesseract-lang",
        type=str,
        default="eng+rus",
        help="Языки OCR для Tesseract, напр. 'eng', 'rus' или 'eng+rus'",
    )

    args = parser.parse_args()

    sorter = ImageSorter(
        unknown_threshold=args.unknown_threshold,
        text_threshold=args.text_threshold,
        tesseract_lang=args.tesseract_lang,
    )
    sorter.sort_recursive(args.folder)


if __name__ == "__main__":
    main()
