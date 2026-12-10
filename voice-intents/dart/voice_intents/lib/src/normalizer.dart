import 'dart:typed_data';

import 'config_loader.dart';
import 'models.dart';

class Normalizer {
  Normalizer._({
    required this.charMap,
    required this.dropRanges,
    required this.latinRanges,
    required this.separatorRanges,
    required this.maxRepeat,
  });

  factory Normalizer.fromJson(Map<String, dynamic> rules) {
    final rawMap = rules['map'] as Map<String, dynamic>;
    final charMap = <String, String>{
      for (final entry in rawMap.entries) entry.key: entry.value as String,
    };
    for (final start in rules['digit_starts'] as List<dynamic>) {
      final base = (start as num).toInt();
      for (var d = 0; d < 10; d++) {
        charMap[String.fromCharCode(base + d)] = d.toString();
      }
    }
    return Normalizer._(
      charMap: charMap,
      dropRanges: _parseRanges(rules['drop_ranges'] as List<dynamic>),
      latinRanges: _parseRanges(rules['latin_ranges'] as List<dynamic>),
      separatorRanges: _parseRanges(rules['separator_ranges'] as List<dynamic>),
      maxRepeat: (rules['max_repeat'] as num).toInt(),
    );
  }

  factory Normalizer.fromBytes(Uint8List bytes) =>
      Normalizer.fromJson(decodeJsonBytes(bytes));

  factory Normalizer.fromFile(String path) =>
      Normalizer.fromJson(decodeJsonFile(path));

  final Map<String, String> charMap;
  final List<(int, int)> dropRanges;
  final List<(int, int)> latinRanges;
  final List<(int, int)> separatorRanges;
  final int maxRepeat;

  static List<(int, int)> _parseRanges(List<dynamic> raw) {
    return raw.map((dynamic pair) {
      final list = pair as List<dynamic>;
      return ((list[0] as num).toInt(), (list[1] as num).toInt());
    }).toList(growable: false);
  }

  static bool _inRanges(int code, List<(int, int)> ranges) {
    for (final range in ranges) {
      if (code >= range.$1 && code <= range.$2) return true;
    }
    return false;
  }

  String _collapseRepeats(String input) {
    final out = StringBuffer();
    int? prev;
    var run = 0;
    for (final rune in input.runes) {
      run = (prev != null && prev == rune) ? run + 1 : 1;
      if (run <= maxRepeat) {
        out.writeCharCode(rune);
        prev = rune;
      }
    }
    return out.toString();
  }

  NormalizedText normalize(String raw) {
    final kept = StringBuffer();
    var hasLatin = false;
    for (final code in raw.runes) {
      if (_inRanges(code, latinRanges)) {
        hasLatin = true;
        kept.write(' ');
      } else if (_inRanges(code, dropRanges)) {
        continue;
      } else if (_inRanges(code, separatorRanges)) {
        kept.write(' ');
      } else {
        final ch = String.fromCharCode(code);
        kept.write(charMap[ch] ?? ch);
      }
    }
    final collapsed = _collapseRepeats(kept.toString()).trim();
    final text = collapsed.isEmpty
        ? ''
        : collapsed.split(RegExp(r'\s+')).join(' ');
    return NormalizedText(text: text, hasLatin: hasLatin);
  }
}
