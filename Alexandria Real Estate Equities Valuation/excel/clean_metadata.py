"""Replace the editor name that Excel stamps into the workbook on save."""
import re
import sys
import zipfile
from pathlib import Path

path = Path(sys.argv[1])
temporary = path.with_suffix(".tmp")
with zipfile.ZipFile(path) as source, zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as target:
    for item in source.infolist():
        data = source.read(item.filename)
        if item.filename == "docProps/core.xml":
            data = re.sub(rb"<cp:lastModifiedBy>.*?</cp:lastModifiedBy>",
                          b"<cp:lastModifiedBy>skamma21</cp:lastModifiedBy>", data)
        elif item.filename == "xl/workbook.xml":
            data = re.sub(rb"<x15ac:absPath [^>]*/>", b"", data)
        target.writestr(item, data)
temporary.replace(path)
