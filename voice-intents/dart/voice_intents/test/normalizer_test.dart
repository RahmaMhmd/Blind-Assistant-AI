import 'dart:convert';
import 'dart:io';

import 'package:test/test.dart';
import 'package:voice_intents/voice_intents.dart';

void main() {
  test('normalizer matches all cases in normalizer_cases.json', () {
    final norm = Normalizer.fromFile('../../config/normalizer.json');
    final rawJson = File('../../tests/normalizer_cases.json').readAsStringSync();
    final cases = jsonDecode(rawJson) as List<dynamic>;

    expect(cases, isNotEmpty);
    for (final item in cases) {
      final map = item as Map<String, dynamic>;
      final res = norm.normalize(map['raw'] as String);
      expect(res.text, equals(map['text']), reason: 'raw=${map['raw']}');
      expect(res.hasLatin, equals(map['has_latin']), reason: 'raw=${map['raw']}');
    }
  });
}
