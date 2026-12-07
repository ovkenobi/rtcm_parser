#!/usr/bin/env python3
"""
RTCM 2.3 Parser (исправленная версия с корректной структурой Type 1 и Type 31)
"""

import sys
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class RTCMWord:
    """30-битное слово RTCM: 24 бита данных + 6 бит parity."""
    data: int
    parity: int
    raw_30bit: int


@dataclass
class RTCMHeader:
    """Заголовок сообщения RTCM 2.3"""
    preamble: int
    msg_type: int
    station_id: int
    modified_z_count: int
    sequence_num: int
    message_length: int
    station_health: int


@dataclass
class RTCMMessage:
    """Сообщение RTCM 2.3"""
    header: RTCMHeader
    data_words: List[RTCMWord]
    raw_bytes: bytes

    @property
    def msg_type(self) -> int:
        return self.header.msg_type

    @property
    def station_id(self) -> int:
        return self.header.station_id

    @property
    def num_words(self) -> int:
        return 2 + len(self.data_words)

    @property
    def z_count_seconds(self) -> float:
        return self.header.modified_z_count * 0.6


class RTCM23Parser:
    """Парсер для RTCM версии 2.3"""

    PREAMBLE = 0x66

    MSG_TYPES = {
        1:  "Differential GPS Corrections",
        2:  "Delta Differential GPS Corrections",
        3:  "Reference Station Parameters (ECEF)",
        4:  "Reference Station Datum",
        5:  "GPS Constellation Health",
        6:  "Null Message",
        7:  "Radio Beacon Almanac",
        9:  "GPS Partial Correction Set",
        14: "GPS Time of Week",
        16: "Special Message (ASCII)",
        18: "RTK Uncorrected Carrier Phase",
        19: "RTK Uncorrected Pseudorange",
        20: "RTK Carrier Phase Corrections",
        21: "RTK Pseudorange Corrections",
        23: "Antenna Type Definition",
        24: "Antenna Reference Point (ARP)",
        31: "Differential GLONASS Corrections",
        32: "GLONASS Reference Station Parameters",
        33: "GLONASS Constellation Health",
        34: "GLONASS RTK Uncorrected Carrier Phase",
        35: "GLONASS RTK Uncorrected Pseudorange",
        36: "GLONASS Special Message",
        37: "GNSS System Time Offset",
        38: "GLONASS RTK Carrier Phase Corrections",
        39: "GLONASS RTK Pseudorange Corrections",
        59: "Proprietary Message"
    }

    UDRE_TABLE = {
        0: "< 1.0 (0.02 m)",
        1: "1.0 - 2.0",
        2: "2.0 - 4.0",
        3: ">= 4.0 / Don't Use"
    }

    # Коэффициенты для вычисления 6 parity-бит:
    # D29*, D30*, d1 ... d24.
    PARITY_TABLE = (
        0x29, 0x16, 0x2A, 0x34, 0x3B, 0x1C, 0x2F, 0x37,
        0x1A, 0x0D, 0x07, 0x23, 0x31, 0x38, 0x3D, 0x3E,
        0x1F, 0x0E, 0x26, 0x32, 0x19, 0x2C, 0x16, 0x0B,
        0x25, 0x13
    )

    def __init__(self):
        self.messages: List[RTCMMessage] = []
        self.skipped_bytes_count = 0

    @staticmethod
    def reverse_6_bits(val: int) -> int:
        result = 0
        for i in range(6):
            if (val >> i) & 1:
                result |= (1 << (5 - i))
        return result

    @classmethod
    def compute_parity(cls, data: int, d29: int, d30: int) -> int:
        """Вычисляет 6 parity-бит для 24-битного data-слова."""
        value = (d29 << 25) | (d30 << 24) | (data & 0xFFFFFF)
        parity = 0
        for i in range(26):
            if (value >> (25 - i)) & 1:
                parity ^= cls.PARITY_TABLE[i]
        return parity

    @classmethod
    def _decode_word_raw(cls, bytes_5: bytes) -> Optional[int]:
        """Собирает 30-битное слово из пяти 6-of-8 байт."""
        if len(bytes_5) != 5:
            return None

        for b in bytes_5:
            if (b & 0xC0) != 0x40:
                return None

        groups = [cls.reverse_6_bits(b & 0x3F) for b in bytes_5]
        return ((groups[0] << 24) | (groups[1] << 18) |
                (groups[2] << 12) | (groups[3] << 6) | groups[4])

    def _decode_raw_word(self, raw_30bit: int, d29: int, d30: int) -> Optional[RTCMWord]:
        """
        Снимает инверсию data-битов и проверяет parity.

        D30* предыдущего слова определяет, инвертированы ли 24 data-бита.
        """
        transmitted_data = (raw_30bit >> 6) & 0xFFFFFF
        parity = raw_30bit & 0x3F
        data = transmitted_data ^ (0xFFFFFF if d30 else 0)

        if self.compute_parity(data, d29, d30) != parity:
            return None

        return RTCMWord(data=data, parity=parity, raw_30bit=raw_30bit)

    def decode_word(self, bytes_5: bytes, d29: int, d30: int) -> Optional[RTCMWord]:
        """Декодирует и проверяет одно 30-битное слово."""
        raw_30bit = self._decode_word_raw(bytes_5)
        if raw_30bit is None:
            return None
        return self._decode_raw_word(raw_30bit, d29, d30)

    def parse_header(self, word1: RTCMWord, word2: RTCMWord) -> Optional[RTCMHeader]:
        preamble = (word1.data >> 16) & 0xFF
        if preamble != self.PREAMBLE:
            return None

        return RTCMHeader(
            preamble=preamble,
            msg_type=(word1.data >> 10) & 0x3F,
            station_id=word1.data & 0x3FF,
            modified_z_count=(word2.data >> 11) & 0x1FFF,
            sequence_num=(word2.data >> 8) & 0x7,
            message_length=(word2.data >> 3) & 0x1F,
            station_health=word2.data & 0x7
        )

    def _try_parse_at(self, raw_words: List[Optional[int]], start: int,
                      d29: int, d30: int
                      ) -> Optional[Tuple[List[RTCMWord], int, int, int]]:
        """Пробует разобрать сообщение с заданной позиции и seed-битами."""
        words: List[RTCMWord] = []
        total_words: Optional[int] = None
        i = start

        while i < len(raw_words):
            raw_30bit = raw_words[i]
            if raw_30bit is None:
                return None

            word = self._decode_raw_word(raw_30bit, d29, d30)
            if word is None:
                return None

            words.append(word)
            d29 = (word.parity >> 1) & 1
            d30 = word.parity & 1

            if len(words) == 1:
                if ((word.data >> 16) & 0xFF) != self.PREAMBLE:
                    return None
            elif len(words) == 2:
                header = self.parse_header(words[0], words[1])
                if header is None:
                    return None
                total_words = 2 + header.message_length
                if start + total_words > len(raw_words):
                    return None

            if total_words is not None and len(words) >= total_words:
                return words, total_words, d29, d30

            i += 1

        return None

    def find_and_parse_messages(self, data: bytes) -> List[RTCMMessage]:
        """
        Ищет сообщения по границам 5-байтовых слов.

        data должен содержать только байты 6-of-8. Для каждого слова
        проверяется preamble, parity и длина сообщения.
        """
        messages: List[RTCMMessage] = []
        skipped = 0

        full_words = len(data) // 5
        raw_words: List[Optional[int]] = [
            self._decode_word_raw(data[i * 5:(i + 1) * 5])
            for i in range(full_words)
        ]
        skipped += len(data) - full_words * 5

        state: Optional[Tuple[int, int]] = None
        i = 0

        while i < len(raw_words):
            if raw_words[i] is None:
                skipped += 5
                i += 1
                state = None
                continue

            seeds: List[Tuple[int, int]] = []
            if state is not None:
                seeds.append(state)
            for seed in ((0, 0), (0, 1), (1, 0), (1, 1)):
                if seed != state:
                    seeds.append(seed)

            parsed = None
            for seed in seeds:
                parsed = self._try_parse_at(raw_words, i, seed[0], seed[1])
                if parsed is not None:
                    break

            if parsed is None:
                skipped += 5
                i += 1
                state = None
                continue

            words, total_words, next_d29, next_d30 = parsed
            header = self.parse_header(words[0], words[1])
            if header is None:
                skipped += 5
                i += 1
                state = None
                continue

            messages.append(RTCMMessage(
                header=header,
                data_words=words[2:],
                raw_bytes=data[i * 5:(i + total_words) * 5]
            ))

            i += total_words
            state = (next_d29, next_d30)

        self.skipped_bytes_count = skipped
        self.messages = messages
        return messages

    @staticmethod
    def _extract_bits(words: List[RTCMWord], start_bit: int, num_bits: int) -> int:
        result = 0
        for i in range(num_bits):
            bit_pos = start_bit + i
            word_idx = bit_pos // 24
            bit_in_word = 23 - (bit_pos % 24)

            if word_idx >= len(words):
                break

            if (words[word_idx].data >> bit_in_word) & 1:
                result |= (1 << (num_bits - 1 - i))

        return result

    @staticmethod
    def _to_signed(val: int, bits: int) -> int:
        if val >= (1 << (bits - 1)):
            val -= (1 << bits)
        return val

    @staticmethod
    def _satellite_id(raw_id: int) -> int:
        return 32 if raw_id == 0 else raw_id

    def decode_type1(self, msg: RTCMMessage) -> Optional[Dict]:
        """
        Декодирует сообщение Type 1 (Differential GPS Corrections).

        Структура данных после заголовка, 40 бит на спутник:
        - FS (Scale Factor): 1 бит
        - UDRE: 2 бита
        - Satellite ID: 5 бит
        - PRC: 16 бит (signed)
        - RRC: 8 бит (signed)
        - IOD: 8 бит

        Количество спутников: data_bits // 40.
        """
        if msg.msg_type != 1 or not msg.data_words:
            return None

        total_bits = len(msg.data_words) * 24
        num_sats = total_bits // 40

        if num_sats <= 0 or num_sats > 12:
            return None

        satellites = []

        for idx in range(num_sats):
            bit_offset = idx * 40

            fs = self._extract_bits(msg.data_words, bit_offset, 1)
            bit_offset += 1

            udre = self._extract_bits(msg.data_words, bit_offset, 2)
            bit_offset += 2

            sat_id = self._satellite_id(
                self._extract_bits(msg.data_words, bit_offset, 5)
            )
            bit_offset += 5

            prc_raw = self._to_signed(
                self._extract_bits(msg.data_words, bit_offset, 16), 16
            )
            bit_offset += 16

            rrc_raw = self._to_signed(
                self._extract_bits(msg.data_words, bit_offset, 8), 8
            )
            bit_offset += 8

            iod = self._extract_bits(msg.data_words, bit_offset, 8)
            bit_offset += 8

            prc_scale = 0.02 if fs == 0 else 0.32
            rrc_scale = 0.002 if fs == 0 else 0.032
            usable = prc_raw != -32768 and rrc_raw != -128

            satellites.append({
                'fs': fs,
                'udre': udre,
                'sat_id': sat_id,
                'iod': iod,
                'prc': prc_raw * prc_scale if usable else None,
                'rrc': rrc_raw * rrc_scale if usable else None
            })

        return {
            'num_sats': num_sats,
            'satellites': satellites
        }

    def decode_type31(self, msg: RTCMMessage) -> Optional[Dict]:
        """
        Декодирует сообщение Type 31 (Differential GLONASS Corrections).

        Структура данных после заголовка, 40 бит на спутник:
        - FS (Scale Factor): 1 бит
        - UDRE: 2 бита
        - Satellite ID: 5 бит
        - PRC: 16 бит (signed)
        - RRC: 8 бит (signed)
        - Change: 1 бит
        - TOD: 7 бит (единица измерения 30 секунд)

        Количество спутников: data_bits // 40.
        """
        if msg.msg_type != 31 or not msg.data_words:
            return None

        total_bits = len(msg.data_words) * 24
        num_sats = total_bits // 40

        if num_sats <= 0 or num_sats > 12:
            return None

        satellites = []

        for idx in range(num_sats):
            bit_offset = idx * 40

            fs = self._extract_bits(msg.data_words, bit_offset, 1)
            bit_offset += 1

            udre = self._extract_bits(msg.data_words, bit_offset, 2)
            bit_offset += 2

            sat_id = self._satellite_id(
                self._extract_bits(msg.data_words, bit_offset, 5)
            )
            bit_offset += 5

            prc_raw = self._to_signed(
                self._extract_bits(msg.data_words, bit_offset, 16), 16
            )
            bit_offset += 16

            rrc_raw = self._to_signed(
                self._extract_bits(msg.data_words, bit_offset, 8), 8
            )
            bit_offset += 8

            change = self._extract_bits(msg.data_words, bit_offset, 1)
            bit_offset += 1

            tod = self._extract_bits(msg.data_words, bit_offset, 7)
            bit_offset += 7

            prc_scale = 0.02 if fs == 0 else 0.32
            rrc_scale = 0.002 if fs == 0 else 0.032
            usable = prc_raw != -32768 and rrc_raw != -128

            satellites.append({
                'fs': fs,
                'udre': udre,
                'sat_id': sat_id,
                'change': change,
                'tod': tod,
                'tod_seconds': tod * 30,
                'prc': prc_raw * prc_scale if usable else None,
                'rrc': rrc_raw * rrc_scale if usable else None
            })

        return {
            'num_sats': num_sats,
            'satellites': satellites
        }

    @staticmethod
    def _filter_hex_lines(hex_text: str) -> Tuple[bytes, int]:
        """
        Оставляет только строки с корректным 6-of-8 потоком.

        Возвращает очищенные байты и количество отброшенных байт.
        """
        clean = bytearray()
        skipped = 0

        for line in hex_text.splitlines():
            text = ''.join(line.split())
            if not text:
                continue

            try:
                chunk = bytes.fromhex(text)
            except ValueError:
                skipped += (len(text) + 1) // 2
                continue

            if len(chunk) % 5 != 0 or any((b & 0xC0) != 0x40 for b in chunk):
                skipped += len(chunk)
                continue

            clean.extend(chunk)

        return bytes(clean), skipped

    def parse_stream(self, hex_data: str) -> List[RTCMMessage]:
        clean_data, skipped = self._filter_hex_lines(hex_data)
        messages = self.find_and_parse_messages(clean_data)
        self.skipped_bytes_count += skipped
        return messages

    def parse_file(self, filename: str) -> List[RTCMMessage]:
        with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
            return self.parse_stream(f.read())

    def print_summary(self):
        print(f"\n{'='*70}")
        print("СВОДКА ПО RTCM 2.3 ПОТОКУ")
        print(f"{'='*70}")
        print(f"Всего найдено сообщений: {len(self.messages)}")
        print(f"Пропущено байт (служебные/мусор): {self.skipped_bytes_count}")
        print()

        type_counts = {}
        for msg in self.messages:
            type_counts[msg.msg_type] = type_counts.get(msg.msg_type, 0) + 1

        print("Типы сообщений:")
        for msg_type, count in sorted(type_counts.items()):
            msg_name = self.MSG_TYPES.get(msg_type, f"Unknown Type {msg_type}")
            print(f"  Type {msg_type:2d}: {count:3d} шт. - {msg_name}")
        print(f"{'='*70}")

    @staticmethod
    def _format_value(value: Optional[float], width: int, precision: int) -> str:
        if value is None:
            return f"{'N/A':>{width}}"
        return f"{value:>{width}.{precision}f}"

    def _print_type1_details(self, msg: RTCMMessage):
        decoded = self.decode_type1(msg)
        if decoded is None:
            print("  [!] Не удалось декодировать Type 1")
            return

        print(f"  GPS Time (Z-count): {msg.header.modified_z_count} "
              f"({msg.z_count_seconds:.1f} сек внутри часа)")
        print(f"  Спутников в поправках: {decoded['num_sats']}")
        print()
        print(f"  {'№':>3} | {'SatID':>5} | {'FS':>2} | {'UDRE':>4} | {'IOD':>5} | "
              f"{'PRC, м':>10} | {'RRC, м/с':>10}")
        print(f"  {'-'*3}-+-{'-'*5}-+-{'-'*2}-+-{'-'*4}-+-{'-'*5}-+-{'-'*10}-+-{'-'*10}")

        for idx, sat in enumerate(decoded['satellites'], 1):
            prc = self._format_value(sat['prc'], 10, 3)
            rrc = self._format_value(sat['rrc'], 10, 4)
            print(f"  {idx:3d} | {sat['sat_id']:5d} | {sat['fs']:2d} | "
                  f"{sat['udre']:4d} | {sat['iod']:5d} | "
                  f"{prc} | {rrc}")

    def _print_type31_details(self, msg: RTCMMessage):
        decoded = self.decode_type31(msg)
        if decoded is None:
            print("  [!] Не удалось декодировать Type 31")
            return

        print(f"  GPS Time (Z-count): {msg.header.modified_z_count} "
              f"({msg.z_count_seconds:.1f} сек внутри часа)")
        print(f"  Спутников в поправках: {decoded['num_sats']}")
        print()
        print(f"  {'№':>3} | {'SatID':>5} | {'FS':>2} | {'UDRE':>4} | "
              f"{'Chg':>3} | {'TOD':>4} | {'TOD, с':>7} | "
              f"{'PRC, м':>10} | {'RRC, м/с':>10}")
        print(f"  {'-'*3}-+-{'-'*5}-+-{'-'*2}-+-{'-'*4}-+-{'-'*3}-+-{'-'*4}-+-{'-'*7}-+-"
              f"{'-'*10}-+-{'-'*10}")

        for idx, sat in enumerate(decoded['satellites'], 1):
            prc = self._format_value(sat['prc'], 10, 3)
            rrc = self._format_value(sat['rrc'], 10, 4)
            print(f"  {idx:3d} | {sat['sat_id']:5d} | {sat['fs']:2d} | "
                  f"{sat['udre']:4d} | {sat['change']:3d} | {sat['tod']:4d} | "
                  f"{sat['tod_seconds']:7d} | {prc} | {rrc}")

    def print_messages(self):
        for idx, msg in enumerate(self.messages, 1):
            if msg.msg_type not in (1, 31):
                continue

            msg_name = self.MSG_TYPES.get(msg.msg_type, "Unknown")
            print(f"\nСообщение {idx}: Type {msg.msg_type} ({msg_name})")
            print(f"  Station ID: {msg.station_id}")
            print(f"  Длина: {msg.header.message_length} слов данных "
                  f"({len(msg.raw_bytes)} байт)")

            if msg.msg_type == 1:
                self._print_type1_details(msg)
            elif msg.msg_type == 31:
                self._print_type31_details(msg)


def main() -> int:
    if len(sys.argv) < 2:
        print("Использование: python rtcm_parser.py <hex-файл>")
        return 1

    parser = RTCM23Parser()
    try:
        parser.parse_file(sys.argv[1])
    except OSError as exc:
        print(f"Ошибка чтения файла: {exc}")
        return 1

    parser.print_summary()
    parser.print_messages()

    print("\n\nОбработка завершена успешно!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
