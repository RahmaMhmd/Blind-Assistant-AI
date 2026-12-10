import 'dart:convert';
import 'dart:io';

import 'package:test/test.dart';
import 'package:voice_intents/voice_intents.dart';

void main() {
  test('matches every case in build/golden.json within 1e-5', () {
    final engine = VoiceIntentEngine.fromBytes(
      File('../../build/model.json').readAsBytesSync(),
      normalizerBytes: File('../../config/normalizer.json').readAsBytesSync(),
      commandsBytes: File('../../data/commands.v1.json').readAsBytesSync(),
      slotsBytes: File('../../data/slots.json').readAsBytesSync(),
      repliesBytes: File('../../config/reply_words.json').readAsBytesSync(),
      spokenNamesBytes: File('../../config/spoken_names.json').readAsBytesSync(),
    );
    final golden = jsonDecode(
      File('../../build/golden.json').readAsStringSync(),
    ) as Map<String, dynamic>;
    final cases = golden['cases'] as List<dynamic>;

    expect(cases, isNotEmpty);
    for (final item in cases) {
      final c = item as Map<String, dynamic>;
      final raw = c['raw'] as String;
      final d = engine.decide(raw);
      final norm = engine.normalizer.normalize(raw);

      expect(norm.text, equals(c['text']), reason: 'text raw=$raw');
      expect(norm.hasLatin, equals(c['has_latin']), reason: 'latin raw=$raw');
      expect(d.status, equals(c['status']), reason: 'status raw=$raw');
      expect(d.reason, equals(c['reason']), reason: 'reason raw=$raw');
      expect(d.intent, equals(c['intent']), reason: 'intent raw=$raw');

      final expectedScores = c['scores'] as Map<String, dynamic>;
      if (expectedScores.isNotEmpty) {
        final actual = engine.probabilities(raw);
        for (final entry in expectedScores.entries) {
          final want = (entry.value as num).toDouble();
          final got = actual[entry.key]!;
          expect((got - want).abs(), lessThanOrEqualTo(1e-5),
              reason: 'prob ${entry.key} raw=$raw got=$got want=$want');
        }
      }
    }
  });

  test('loads from file, extracts slots, and checks yes/no replies', () {
    final engine = VoiceIntentEngine.fromFile('../../build/model.json');
    final replies = jsonDecode(
      File('../../config/reply_words.json').readAsStringSync(),
    ) as Map<String, dynamic>;
    final yesList = (replies['yes'] as List<dynamic>).cast<String>();
    final noList = (replies['no'] as List<dynamic>).cast<String>();

    for (final word in yesList) {
      expect(engine.parseReply(word), equals('yes'));
    }
    for (final word in noList) {
      expect(engine.parseReply(word), equals('no'));
    }
    expect(engine.parseReply('${yesList.first} ${noList.first}'), isNull);
    expect(engine.parseReply(''), isNull);

    final slotsSpec = jsonDecode(
      File('../../data/slots.json').readAsStringSync(),
    ) as Map<String, dynamic>;
    final placeMap = (slotsSpec['slots'] as Map<String, dynamic>)['place_type']
        as Map<String, dynamic>;
    final pharmacyAlias = (placeMap['pharmacy'] as List<dynamic>).first as String;
    final clitic = (slotsSpec['clitics'] as List<dynamic>).first as String;
    final extracted = engine.decide('$clitic$pharmacyAlias');
    expect(extracted.text, isNotEmpty);
    final reply = engine.askConfirmReply('pause');
    expect(reply, isNotEmpty);
  });
}
