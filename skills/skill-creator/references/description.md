# Tuning the description

## 1. Queries

Write about 20 realistic requests to a JSON file, about half that should activate the skill and half that should not. Negative ones should be near misses that share words with the skill. Use the user's language and phrasing. Ask the user to check the labels.

```json
[{"query": "...", "should_trigger": true}]
```

## 2. Simulated round

```
python <creator>/scripts/trigger.py prepare --skill <skill-dir> --queries q.json --workspace <ws> --skills-dir <installed-skills-dir>
```

Paste the printed prompt file into a new chat and save the JSON answer to a file. Repeat in other new chats for steadier numbers. Then:

```
python <creator>/scripts/trigger.py score --workspace <ws> --answers answer1.json answer2.json
```

Queries are split 60/40. You see the failures for the train part only; the test part gives just a score, so the description is not fitted to it.

## 3. Iterate

Change the description by the intent behind the train failures; do not paste failed queries into it. Run `prepare` and `score` again, up to 5 rounds. `score` names the round with the best test score. Show the user the old and new text.

## 4. Confirm in real use

The simulation shows all queries at once and only approximates real triggering. Install the skill, type a few test queries into new chats and check whether the agent reads the skill (for example a "Reading Skills" line in its interface).
