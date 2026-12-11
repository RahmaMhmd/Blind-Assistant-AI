# voice_intents (Pure Dart)

Pure Dart Arabic voice intent normalizer, TF-IDF character n-gram logistic regression classifier, confirm-band decision engine, slot extractor, and yes/no reply parser. Zero Flutter dependencies.

## 1. Add the package

In your Flutter app's `pubspec.yaml`:

```yaml
dependencies:
  voice_intents:
    path: ../voice-intents/dart/voice_intents
```

## 2. Ship these asset files

Copy or bundle from `voice-intents` into your app's `assets/` folder and declare them in `pubspec.yaml`:

- Required: `build/model.json` (contains weights, normalizer rules, commands, slots, reply words, confirm band, spoken names)
- Optional overrides (if updating rules without retraining): `config/normalizer.json`, `data/commands.v1.json`, `data/slots.json`, `config/reply_words.json`, `config/spoken_names.json`

```yaml
flutter:
  assets:
    - assets/voice_intents/model.json
```

## 3. Usage example

```dart
import 'package:flutter/services.dart';
import 'package:voice_intents/voice_intents.dart';

final bytes = (await rootBundle.load('assets/voice_intents/model.json')).buffer.asUint8List();
final engine = VoiceIntentEngine.fromBytes(bytes);
final decision = engine.decide(asrText);
if (decision.status == 'ask_confirm') {
  speak(engine.askConfirmReply(decision.intent));
  final answer = engine.parseReply(nextAsrText); // 'yes', 'no', or null
}
```
