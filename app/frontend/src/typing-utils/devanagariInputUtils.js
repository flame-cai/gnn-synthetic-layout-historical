import {
    singleConsonantMap, doubleCharMap, tripleCharMap,
    dependentVowelMap, independentVowelMap, combinedVowelMap,
    potentialVowelKeys, vowelReplacementMap, sequencePrefixes,
    miscMap, simpleInsertMap, // Import new maps
    handleSingleConsonant, insertCharacter, replacePreviousChars,
    applyDependentVowel, replaceConsonantSequence,
    applyNukta, // Import new helper
    HALANT, ZWNJ, ZWJ, NUKTA, ANUSVARA, VISARGA, CANDRABINDU, DANDA, DOUBLE_DANDA, OM // Import constants
  } from './InputClusterCode.js'
  
  let lastEffectiveKey = null;
  const dependentVowelSigns = new Set(Object.values(dependentVowelMap));
  const vowelModifierSigns = new Set([ANUSVARA, VISARGA, CANDRABINDU]);

  // Deferred vowel aliases keep their normal fallback rendering until every
  // key is complete. Dependent aliases render through the consonant path;
  // independent aliases retain their literal prefix keys.
  const renderOpenConsonantTail = (consonants) =>
    HALANT + consonants.map((consonant) => consonant + HALANT).join('') + ZWNJ;
  const openConsonantTail = HALANT + ZWNJ;

  const deferredVowelRules = [
    {
      context: 'dependent',
      prefixKeys: ['L', 'l'],
      completions: { 'i': 'Lli', 'I': 'LlI' },
    },
    {
      context: 'independent',
      prefixKeys: ['R', 'R'],
      completions: { 'i': 'RRi', 'I': 'RRI' },
    },
  ].map((rule) => {
    const renderedPrefixes = rule.context === 'dependent'
      ? rule.prefixKeys.map((_, index) =>
          renderOpenConsonantTail(
            rule.prefixKeys.slice(0, index + 1).map((key) => singleConsonantMap[key]),
          ))
      : rule.prefixKeys.map((_, index) => rule.prefixKeys.slice(0, index + 1).join(''));
    return {
      ...rule,
      renderedPrefixes,
    };
  });

  let pendingVowelPrefix = null;

  export function resetInputState() {
    lastEffectiveKey = null;
    pendingVowelPrefix = null;
  }
  
  export function handleInput(event, devanagariRef) {
    const key = event.key;
    const input = event.target;
    const cursorPosition = input.selectionStart;
    const currentValue = input.value;


    // Helper to check if a character is a "bare" Devanagari consonant
    // (not a matra, not halant, not modifier, etc., just the consonant character itself)
    const isBareDevanagariConsonant = (char) => {
        if (!char || char.length !== 1) return false; // Must be a single character
        const cp = char.charCodeAt(0);
        // Devanagari Unicode block range for consonants:
        // Main consonants: U+0915 (क) to U+0939 (ह)
        // Additional consonants (e.g., ळ, or nukta forms like क़ if they are single codepoints): U+0958 to U+095F
        if ((cp >= 0x0915 && cp <= 0x0939) || (cp >= 0x0958 && cp <= 0x095F)) {
            return true;
        }
        return false;
    };

    const consonantClusterBefore = (position) => {
        const previous = currentValue[position - 1];
        const previous2 = currentValue[position - 2];

        if (isBareDevanagariConsonant(previous)) {
            return { start: position - 1, text: previous };
        }

        if (previous === NUKTA && isBareDevanagariConsonant(previous2)) {
            return { start: position - 2, text: previous2 + previous };
        }

        return null;
    };

    const hasSuffixBeforeCursor = (suffix) => {
        const suffixStart = cursorPosition - suffix.length;
        return suffixStart >= 0 && currentValue.slice(suffixStart, cursorPosition) === suffix;
    };

    const hasRenderedConsonantTailBeforeCursor = (suffix) => {
        const suffixStart = cursorPosition - suffix.length;
        return suffixStart > 0 &&
            hasSuffixBeforeCursor(suffix) &&
            Boolean(consonantClusterBefore(suffixStart));
    };

    const hasRenderedVowelPrefixBeforeCursor = (rule, renderedPrefix) =>
        rule.context === 'dependent'
            ? hasRenderedConsonantTailBeforeCursor(renderedPrefix)
            : hasSuffixBeforeCursor(renderedPrefix);

    const reopenConsonantClusterBeforeMark = () => {
        const cluster = consonantClusterBefore(cursorPosition - 1);
        if (!cluster) return false;

        event.preventDefault();
        const replacement = cluster.text + HALANT + ZWNJ;
        const newValue =
            currentValue.slice(0, cluster.start) +
            replacement +
            currentValue.slice(cursorPosition);
        commitBackspaceEdit(newValue, cluster.start + replacement.length);
        return true;
    };

    const commitBackspaceEdit = (newValue, newCursorPosition, options = {}) => {
        const shouldProtectTrailingHalant =
            newValue[newCursorPosition - 1] === HALANT &&
            (options.protectTrailingHalant || isBareDevanagariConsonant(newValue[newCursorPosition]));

        if (shouldProtectTrailingHalant) {
            newValue =
                newValue.slice(0, newCursorPosition) +
                ZWNJ +
                newValue.slice(newCursorPosition);
            newCursorPosition += 1;
        }

        devanagariRef.value = newValue;
        input.value = newValue;
        input.setSelectionRange(newCursorPosition, newCursorPosition);
    };
  
    // --- Basic Filtering ---
    if (event.metaKey || event.ctrlKey || event.altKey) {
        return;
    }
  
    let effectiveKey = key;
    if (event.shiftKey && key.length === 1 && !key.match(/[a-zA-Z]/)) {
          // Allow Shift + '.' for Nukta trigger? Or other specific combos?
          // For now, treat Shift + non-letter as potentially ignorable or map explicitly
          if (key === '.') { // Allow Shift + '.' if needed later for something else?
               effectiveKey = '.'; // Treat as period for now, can change if needed
          } else {
              lastEffectiveKey = null;
              return;
          }
     } else if (key.length > 1 && key !== 'Backspace') {
         lastEffectiveKey = null;
         return;
     } else if (event.shiftKey && key.length === 1 && key.match(/[A-Z]/)) {
         effectiveKey = key; // Uppercase letter
     } else if (key.length === 1 && key.match(/[a-z]/)) {
         effectiveKey = key; // Lowercase letter
     } else if (key === 'Backspace') {
          effectiveKey = 'Backspace';
     } else if (simpleInsertMap[key] !== undefined) { // Check if it's a simple insert key (digit, space, ., etc.)
          effectiveKey = key;
     } else if (key === '`') { // Keep explicit halant trigger
         effectiveKey = '`';
     } else if (key === '.') { // Allow period
          effectiveKey = '.';
     } else {
          effectiveKey = key; // Any other key passes through to the fallback below
     }
  
    const charM1 = currentValue[cursorPosition - 1];
    const charM2 = currentValue[cursorPosition - 2];
    const charM3 = currentValue[cursorPosition - 3];
    const charM4 = currentValue[cursorPosition - 4];
    const charM5 = currentValue[cursorPosition - 5];
  
    // --- Explicit Halant + ZWNJ ('`' key) ---
    // Insert HALANT + ZWNJ (useful for controlling conjuncts explicitly)
    if (effectiveKey === '`') {
        event.preventDefault();
        const sequence = HALANT + ZWNJ;
        insertCharacter(input, devanagariRef, sequence, cursorPosition);
        lastEffectiveKey = effectiveKey;
        return;
    }
  
    // --- Backspace Handling (Keep existing logic) ---
    if (effectiveKey === 'Backspace') {
        lastEffectiveKey = null; // Reset sequence tracking
        pendingVowelPrefix = null;
        if (dependentVowelSigns.has(charM1)) {
            if (reopenConsonantClusterBeforeMark()) return;
        }
        if (vowelModifierSigns.has(charM1) && consonantClusterBefore(cursorPosition - 1)) {
            if (reopenConsonantClusterBeforeMark()) return;
        }
        if (charM1 === ZWNJ && charM2 === HALANT && cursorPosition >=3 ) {
            event.preventDefault();
            const newValue = currentValue.slice(0, cursorPosition - 3) + currentValue.slice(cursorPosition);
            commitBackspaceEdit(newValue, cursorPosition - 3);
            return;
        }
         else if (charM2 === HALANT && cursorPosition >= 2) {
             event.preventDefault();
             const newValue = currentValue.slice(0, cursorPosition - 1) + currentValue.slice(cursorPosition);
             commitBackspaceEdit(newValue, cursorPosition - 1, { protectTrailingHalant: true });
             return;
         }
        else {
            queueMicrotask(() => { devanagariRef.value = input.value; });
            return;
        }
    }

    // --- Deferred multi-key vowel aliases ---
    // Invariant: resolve an alias only when its normal fallback is still
    // immediately before the same cursor in the same input. Otherwise,
    // preserve that fallback and continue with ordinary typing.
    const pendingPrefix = pendingVowelPrefix;
    pendingVowelPrefix = null;
    let prefixAdvanced = false;

    if (pendingPrefix &&
        pendingPrefix.input === input &&
        pendingPrefix.cursorPosition === cursorPosition) {
        const { rule, matchedPrefixLength } = pendingPrefix;
        const renderedPrefix = rule.renderedPrefixes[matchedPrefixLength - 1];

        if (hasRenderedVowelPrefixBeforeCursor(rule, renderedPrefix)) {
            const nextPrefixKey = rule.prefixKeys[matchedPrefixLength];
            if (nextPrefixKey && effectiveKey === nextPrefixKey) {
                const nextRenderedPrefix = rule.renderedPrefixes[matchedPrefixLength];
                pendingVowelPrefix = {
                    rule,
                    matchedPrefixLength: matchedPrefixLength + 1,
                    input,
                    cursorPosition:
                        cursorPosition + nextRenderedPrefix.length - renderedPrefix.length,
                };
                prefixAdvanced = true;
            } else if (matchedPrefixLength === rule.prefixKeys.length) {
                const vowelKey = rule.completions[effectiveKey];
                const vowelMap = rule.context === 'dependent'
                    ? dependentVowelMap
                    : independentVowelMap;
                const vowel = vowelMap[vowelKey];
                if (vowelKey && vowel) {
                    event.preventDefault();
                    replacePreviousChars(
                        input,
                        devanagariRef,
                        renderedPrefix.length,
                        vowel,
                        cursorPosition,
                    );
                    lastEffectiveKey = effectiveKey;
                    return;
                }
            }
        }
    }

    if (!prefixAdvanced) {
        const hasOpenConsonant = hasRenderedConsonantTailBeforeCursor(openConsonantTail);
        const startingRule = deferredVowelRules.find((rule) =>
            effectiveKey === rule.prefixKeys[0] &&
            (rule.context === 'dependent' ? hasOpenConsonant : !hasOpenConsonant));
        if (startingRule) {
            const firstRenderedPrefix = startingRule.renderedPrefixes[0];
            const initialRenderedLength = startingRule.context === 'dependent'
                ? openConsonantTail.length
                : 0;
            pendingVowelPrefix = {
                rule: startingRule,
                matchedPrefixLength: 1,
                input,
                cursorPosition:
                    cursorPosition + firstRenderedPrefix.length - initialRenderedLength,
            };
        }
    }

    // --- Deferred Vocalic R Matra (R + u) ---
    // Preserve R as a literal fallback key unless it is completed as R+u
    // immediately after an open consonant sequence: C + Halant + ZWNJ + R.
    if (
        effectiveKey === 'u' &&
        lastEffectiveKey === 'R' &&
        cursorPosition >= 4 &&
        charM1 === 'R' &&
        charM2 === ZWNJ &&
        charM3 === HALANT &&
        dependentVowelMap['Ru']
    ) {
        event.preventDefault();
        replacePreviousChars(input, devanagariRef, 4, charM4 + dependentVowelMap['Ru'], cursorPosition);
        lastEffectiveKey = effectiveKey;
        return;
    }
  
    // --- Simple Insertions (Space, Digits, ZWJ, ZWNJ, Period, Avagraha etc.) ---
    if (simpleInsertMap[effectiveKey] !== undefined) {
        event.preventDefault();
        const charToInsert = simpleInsertMap[effectiveKey];
        insertCharacter(input, devanagariRef, charToInsert, cursorPosition);
        // Reset last key for space and punctuation, but maybe not for ZWJ/ZWNJ?
        if (charToInsert === ' ' || charToInsert === '.' || charToInsert === AVAGRAHA ) {
            lastEffectiveKey = null;
        } else {
            lastEffectiveKey = effectiveKey; // Keep sequence potential for digits? or ZWJ/ZWNJ? Let's update.
        }
        return;
    }
  
    // --- Miscellaneous Sequence Handling (MM, ff, .N, om) ---
    let potentialMiscSequence = '';
    let miscSequenceHandled = false;
    if (lastEffectiveKey && sequencePrefixes[lastEffectiveKey]?.includes(effectiveKey)) {
          potentialMiscSequence = lastEffectiveKey + effectiveKey;
  
          // Check for MM (Chandrabindu)
          if (potentialMiscSequence === 'MM' && charM1 === ANUSVARA) {
               event.preventDefault();
               replacePreviousChars(input, devanagariRef, 1, CANDRABINDU, cursorPosition);
               miscSequenceHandled = true;
          }
          // Check for ff (Double Danda) - Note conflict with consonant 'f'
          // Prioritize 'ff' if previous was DANDA.
          else if (potentialMiscSequence === 'ff' && charM1 === DANDA) {
               event.preventDefault();
               replacePreviousChars(input, devanagariRef, 1, DOUBLE_DANDA, cursorPosition);
               miscSequenceHandled = true;
          }
           // Check for .N (Nukta)
           else if (potentialMiscSequence === '.N') {
              // Requires C+H+ZWNJ context
              if (cursorPosition >= 3 && charM1 === ZWNJ && charM2 === HALANT && !potentialVowelKeys.has(charM3) /* Ensure it's a consonant base */ ) {
                   event.preventDefault();
                   applyNukta(input, devanagariRef, cursorPosition); // Use helper
                   miscSequenceHandled = true;
              } else {
                  // Prevent default insertion of 'N'? Or allow 'N'? Let's prevent.
                  event.preventDefault();
                  // Don't set miscSequenceHandled = true, let 'N' be potentially handled later if needed
                  lastEffectiveKey = effectiveKey; // Update last key to N
                  return; // Exit early, nukta cannot be applied here
              }
           }
           // Check for om
           else if (potentialMiscSequence === 'om' && miscMap[potentialMiscSequence]) {
               event.preventDefault();
               insertCharacter(input, devanagariRef, OM, cursorPosition);
               miscSequenceHandled = true;
               lastEffectiveKey = null; // Reset sequence after om
               return; // Handled 'om'
           }
    }
  
    if (miscSequenceHandled) {
          lastEffectiveKey = effectiveKey; // Update last key
          return; // Exit if a misc sequence was handled
    }
  
    // --- Explicit HALANT Insertion ('q' key) ---
    // Only inserts HALANT, potentially removing ZWNJ if present
    if (effectiveKey === 'q') {
        event.preventDefault();
        if (charM1 === ZWNJ && charM2 === HALANT) {
            // We are after C + H + ZWNJ. Replace ZWNJ with H. Net effect: remove ZWNJ.
             replacePreviousChars(input, devanagariRef, 1, '', cursorPosition); // Remove ZWNJ
        } else if (charM1 === ZWNJ) {
             // After explicit HALANT+ZWNJ (` key). Replace ZWNJ with just HALANT.
             replacePreviousChars(input, devanagariRef, 1, HALANT, cursorPosition);
        }
        else {
            // Insert HALANT after a vowel or a consonant+matra
            insertCharacter(input, devanagariRef, HALANT, cursorPosition);
        }
        lastEffectiveKey = effectiveKey;
        return;
    }
  
    // --- Custom 'a' Vowel Handling (Schwa Deletion & Matra Application) ---
    // Define which keys trigger schwa deletion (C+H+ZWNJ -> C)
    const isSchwaDeletionKey = (effectiveKey === 'a' || effectiveKey === 'A');

    // Define which keys trigger 'aa' matra (C -> C+ ा) and what that matra is.
    let aaMatra = null;
    if (effectiveKey === 'a' || effectiveKey === 'A') {
        aaMatra = dependentVowelMap['a']; // Should be 'ा'
    }

    // 1. Handle Schwa Deletion: C + Halant + ZWNJ + 'a'/'A'  --->  C
    if (isSchwaDeletionKey && cursorPosition >= 2 && charM1 === ZWNJ && charM2 === HALANT) {
        // Context: charM3 (Base Consonant) + charM2 (Halant) + charM1 (ZWNJ)
        // Action: Pressing 'a' or 'A' removes Halant + ZWNJ, leaving just charM3.
        event.preventDefault();
        replacePreviousChars(input, devanagariRef, 2, '', cursorPosition); // Removes the last 2 chars (Halant + ZWNJ)
        lastEffectiveKey = effectiveKey; // Update last key
        return; // Crucial: exit after handling
    }

    // 2. Handle 'aa' Matra Application: C + 'a'/'A'  --->  C + ा
    // This executes if the schwa deletion didn't happen (e.g., cursor is after a full consonant).
    if (aaMatra === 'ा' && charM1 && isBareDevanagariConsonant(charM1)) {
        // Context: charM1 is a bare consonant (e.g., 'क', 'ख')
        // Action: Pressing an 'a'-like key appends the 'ा' matra.
        event.preventDefault();
        replacePreviousChars(input, devanagariRef, 1, charM1 + aaMatra, cursorPosition); // Replaces charM1 with charM1 + 'ा'
        lastEffectiveKey = effectiveKey; // Update last key
        return; // Crucial: exit after handling
    }
    // --- END Custom 'a' Vowel Handling ---


    // --- Single Anusvara / Visarga ('M', 'H') Application ---
    if (effectiveKey === 'M' || effectiveKey === 'H') {
        event.preventDefault();
        const modifier = (effectiveKey === 'M') ? ANUSVARA : VISARGA;
  
        if (cursorPosition >= 3 && charM1 === ZWNJ && charM2 === HALANT) {
            // Preceded by C + H + ZWNJ. Replace H+ZWNJ with modifier.
            replacePreviousChars(input, devanagariRef, 2, modifier, cursorPosition); // Remove H+ZWNJ, add modifier
        } else if (cursorPosition > 0 && charM1 !== HALANT) {
             // Preceded by a full character (Vowel or C+Matra). Append modifier.
             insertCharacter(input, devanagariRef, modifier, cursorPosition);
        } else {
            // Context not suitable (e.g., start of input, after halant without ZWNJ)
        }
        lastEffectiveKey = effectiveKey;
        return;
    }
  
      // --- Single Danda Insertion ('f' key) ---
      // Needs careful handling due to 'f' also mapping to consonant 'फ'
      // Rule: If 'f' is pressed AND it wasn't part of 'ff', treat as DANDA *unless*
      // the context implies the consonant 'फ'.
      // Let's prioritize DANDA if not after C+H+ZWNJ.
      if (effectiveKey === 'f') {
          const isConsonantContext = cursorPosition >= 3 && charM1 === ZWNJ && charM2 === HALANT;
          const isConsonantReplacementContext = doubleCharMap['h']?.[charM3] !== undefined && charM1 === ZWNJ && charM2 === HALANT; // e.g., p+h -> ph
  
          // If not likely forming 'फ' or 'ph', insert Danda.
          if (!isConsonantContext && !isConsonantReplacementContext) {
              event.preventDefault();
              insertCharacter(input, devanagariRef, DANDA, cursorPosition);
              lastEffectiveKey = effectiveKey; // Treat as sequence starter for 'ff'
              return;
          }
          // Otherwise, let it fall through to consonant handling below.
      }
  
  
    // --- Consonant Sequence Completion (Triples, Doubles) ---
    // Keep this logic exactly as it was
    const tripleMappings = tripleCharMap[effectiveKey];
    if (tripleMappings && cursorPosition >= 5) {
        if (charM1 === ZWNJ && charM2 === HALANT && charM4 === HALANT) {
            const precedingSequence = charM5 + charM3;
            if (tripleMappings[precedingSequence]) {
                const mapping = tripleMappings[precedingSequence];
                event.preventDefault();
                replaceConsonantSequence(input, devanagariRef, mapping.resultChar, cursorPosition, mapping.remove);
                lastEffectiveKey = effectiveKey; return;
            }
        }
         if (effectiveKey === 'r' && charM1 === ZWNJ && charM2 === HALANT && charM3 === 'श' && tripleMappings['श']) {
              const mapping = tripleMappings['श'];
              event.preventDefault();
              replaceConsonantSequence(input, devanagariRef, mapping.resultChar, cursorPosition, mapping.remove);
              lastEffectiveKey = effectiveKey; return;
         }
    }
    const doubleMappings = doubleCharMap[effectiveKey];
    if (doubleMappings && cursorPosition >= 3) {
         if (charM1 === ZWNJ && charM2 === HALANT) {
            const precedingBase = charM3;
            if (doubleMappings[precedingBase]) {
                const mapping = doubleMappings[precedingBase];
                event.preventDefault();
                replaceConsonantSequence(input, devanagariRef, mapping.resultChar, cursorPosition, mapping.remove);
                lastEffectiveKey = effectiveKey; return;
            }
        }
    }
  
    // --- Vowel Handling Logic (Keep existing logic) ---
    let potentialVowelSequence = '';
    if (lastEffectiveKey && sequencePrefixes[lastEffectiveKey]?.includes(effectiveKey) && potentialVowelKeys.has(effectiveKey[0])) {
         potentialVowelSequence = lastEffectiveKey + effectiveKey;
          if (combinedVowelMap[potentialVowelSequence]) {
              const isDependentContext = charM1 === ZWNJ && charM2 === HALANT && cursorPosition >= 3;
              const isVowelReplacementContext = vowelReplacementMap[charM1]?.[effectiveKey];
  
              if (isVowelReplacementContext) {
                  event.preventDefault();
                  const replacementChar = vowelReplacementMap[charM1][effectiveKey];
                  replacePreviousChars(input, devanagariRef, 1, replacementChar, cursorPosition);
                  lastEffectiveKey = effectiveKey; return;
              } else if (isDependentContext && dependentVowelMap[potentialVowelSequence]) {
                  event.preventDefault();
                  applyDependentVowel(input, devanagariRef, dependentVowelMap[potentialVowelSequence], cursorPosition);
                  lastEffectiveKey = effectiveKey; return;
              } else if (!isDependentContext && independentVowelMap[potentialVowelSequence]) {
                  event.preventDefault();
                  insertCharacter(input, devanagariRef, independentVowelMap[potentialVowelSequence], cursorPosition);
                  lastEffectiveKey = effectiveKey; return;
              }
        }
    }
     // Vowel Replacement Check (single key)
     if (potentialVowelKeys.has(effectiveKey) && charM1 && vowelReplacementMap[charM1]?.[effectiveKey]) {
          event.preventDefault();
          const replacementChar = vowelReplacementMap[charM1][effectiveKey];
          replacePreviousChars(input, devanagariRef, 1, replacementChar, cursorPosition);
          lastEffectiveKey = effectiveKey; return;
     }
     // Single Vowel / Single Consonant Handling
    const isDepContext = charM1 === ZWNJ && charM2 === HALANT && cursorPosition >= 3;
    const devDep = dependentVowelMap[effectiveKey];
    const devIndep = independentVowelMap[effectiveKey];
    const devCons = singleConsonantMap[effectiveKey];
  
    if (isDepContext) {
        if (devDep) {
            event.preventDefault(); applyDependentVowel(input, devanagariRef, devDep, cursorPosition);
            lastEffectiveKey = effectiveKey; return;
        } else if (devCons) {
            event.preventDefault();
            replacePreviousChars(input, devanagariRef, 1, devCons + HALANT + ZWNJ, cursorPosition);
            lastEffectiveKey = effectiveKey; return;
        } else if (devIndep) {
             event.preventDefault();
             replacePreviousChars(input, devanagariRef, 2, devIndep, cursorPosition);
             lastEffectiveKey = effectiveKey; return;
        }
    } else {
        if (devIndep) {
            event.preventDefault(); insertCharacter(input, devanagariRef, devIndep, cursorPosition);
            lastEffectiveKey = effectiveKey; return;
        } else if (devCons) {
            // Check if it's 'f' which should have been handled as Danda already if appropriate
            if (effectiveKey === 'f') {
                 // If we reached here, 'f' should be treated as consonant 'फ'
                 event.preventDefault();
                 handleSingleConsonant(event, devanagariRef, devCons);
                 lastEffectiveKey = effectiveKey; return;
            } else {
               // Handle other consonants normally
               event.preventDefault(); handleSingleConsonant(event, devanagariRef, devCons);
               lastEffectiveKey = effectiveKey; return;
            }
        } else if (devDep) {
            event.preventDefault();
            const standaloneMatra = '\u25CC' + devDep;
            insertCharacter(input, devanagariRef, standaloneMatra, cursorPosition);
            lastEffectiveKey = effectiveKey; return;
        }
    }
  
    // --- Handle 'h' as a single consonant if it didn't form a double/triple ---
    if (effectiveKey === 'h' && !doubleMappings?.[charM3] && !tripleMappings?.[charM5+charM3]) {
         event.preventDefault();
         handleSingleConsonant(event, devanagariRef, 'ह');
         lastEffectiveKey = effectiveKey;
         return;
    }
  
  
    // --- Fallback ---
    lastEffectiveKey = effectiveKey; // Update last key even if default occurs
    queueMicrotask(() => {
        devanagariRef.value = input.value;
    });
  }
