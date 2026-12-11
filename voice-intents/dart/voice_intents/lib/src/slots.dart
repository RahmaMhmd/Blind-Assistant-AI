import 'dart:typed_data';

import 'config_loader.dart';
import 'normalizer.dart';

class SlotExtractor {
  SlotExtractor._({required this.clitics, required this.slots});

  factory SlotExtractor.fromJson(
    Map<String, dynamic> spec,
    Normalizer normalizer,
  ) {
    final clitics = (spec['clitics'] as List<dynamic>)
        .map((dynamic c) => normalizer.normalize(c as String).text)
        .toList(growable: false);
    final rawSlots = spec['slots'] as Map<String, dynamic>;
    final slots = <String, Map<String, List<String>>>{};
    for (final slotEntry in rawSlots.entries) {
      final values = <String, List<String>>{};
      final rawValues = slotEntry.value as Map<String, dynamic>;
      for (final valEntry in rawValues.entries) {
        values[valEntry.key] = (valEntry.value as List<dynamic>)
            .map((dynamic a) => normalizer.normalize(a as String).text)
            .toList(growable: false);
      }
      slots[slotEntry.key] = values;
    }
    return SlotExtractor._(clitics: clitics, slots: slots);
  }

  factory SlotExtractor.fromBytes(Uint8List bytes, Normalizer normalizer) {
    return SlotExtractor.fromJson(decodeJsonBytes(bytes), normalizer);
  }

  factory SlotExtractor.fromFile(String path, Normalizer normalizer) {
    return SlotExtractor.fromJson(decodeJsonFile(path), normalizer);
  }

  final List<String> clitics;
  final Map<String, Map<String, List<String>>> slots;

  bool _aliasInToken(String token, String alias) {
    if (token == alias) return true;
    for (final clitic in clitics) {
      if (token == '$clitic$alias') return true;
    }
    return false;
  }

  Map<String, String> extract(String text, List<String> names) {
    if (names.isEmpty || text.isEmpty) return const <String, String>{};
    final tokens = text.split(' ');
    final found = <String, String>{};
    for (final name in names) {
      final valueMap = slots[name];
      if (valueMap == null) continue;
      for (final entry in valueMap.entries) {
        var matched = false;
        for (final token in tokens) {
          for (final alias in entry.value) {
            if (_aliasInToken(token, alias)) {
              matched = true;
              break;
            }
          }
          if (matched) break;
        }
        if (matched) {
          found[name] = entry.key;
          break;
        }
      }
    }
    return found;
  }
}
