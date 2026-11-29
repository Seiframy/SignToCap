"""Read the official How2Sign front-view ZIP directories and selected members."""
from io import BytesIO
import struct
from zipfile import BadZipFile, ZipFile

from phase5_compare import load_track  # Adds the phase2 import path.
from range_zip import RangedFile

BASE = "https://dataverse.csuc.cat/api/access/datafile"
TRAIN = [(f"{BASE}/{id}", 32_212_254_720)
         for id in (45397, 45398, 45399, 45474, 45479, 45481, 45482, 45483, 45572)]
TRAIN.append((f"{BASE}/45396", 21_645_045_293))
TEST = [(f"{BASE}/13763", 24_941_280_047)]
ARCHIVES = {"train": TRAIN, "test": TEST}


class SplitZipFile(ZipFile):
    """Map the verified PKZIP split layout to physical offsets for ZipFile.open."""

    def _RealGetContents(self):
        stream = self.fp
        stream.seek(-98, 2)
        trailer = stream.read(98)
        end64 = struct.unpack("<4sQ2H2I4Q", trailer[:56])
        locator = struct.unpack("<4sIQI", trailer[56:76])
        end = struct.unpack("<4s4H2IH", trailer[76:])
        last = len(stream.parts) - 1
        if (end64[:2] != (b"PK\x06\x06", 44) or locator[0] != b"PK\x06\x07"
                or locator[1] != last or locator[3] != last + 1 or end[0] != b"PK\x05\x06"
                or end[-1] != 0 or end64[4:6] != (last, last)):
            raise BadZipFile("Unexpected official split ZIP trailer")
        count, size, offset = end64[7:]
        if (not 0 < count < 65535 or not 0 < size <= 2_000_000
                or offset + size != locator[2] or locator[2] + 98 != stream.parts[-1][1]):
            raise BadZipFile("Unexpected official split ZIP directory dimensions")
        offsets = [0]
        for _, length in stream.parts:
            offsets.append(offsets[-1] + length)
        self.start_dir = offsets[last] + offset
        stream.seek(self.start_dir)
        directory = stream.read(size)
        single_disk_end = struct.pack("<4s4H2IH", b"PK\x05\x06", 0, 0, count, count, size, 0, 0)
        with ZipFile(BytesIO(directory + single_disk_end)) as index:
            for entry in index.infolist():
                if not 0 <= entry.volume <= last or not 0 <= entry.header_offset < stream.parts[entry.volume][1]:
                    raise BadZipFile("Member local header lies outside its ZIP part")
                entry.header_offset += offsets[entry.volume]
                self.filelist.append(entry)
                self.NameToInfo[entry.filename] = entry
        boundary = self.start_dir
        for entry in sorted(self.filelist, key=lambda item: item.header_offset, reverse=True):
            entry._end_offset = boundary
            boundary = entry.header_offset


def official_archive(dataset, transfer_limit, block_size=1024**2):
    parts = ARCHIVES[dataset]
    reader = RangedFile(parts, block_size, transfer_limit=transfer_limit)
    return (SplitZipFile if len(parts) > 1 else ZipFile)(reader)
