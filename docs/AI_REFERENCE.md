# JLPT App: AI Reference & Developer Guide

This document serves as a cheat-sheet and architectural reference for any AI or developer working on the JLPT App project. It specifically highlights schemas, data shapes, and common pitfalls to ensure high-quality and bug-free generation of code and content.

## 1. Core Architecture

- **Framework**: Next.js (App Router), React, TypeScript.
- **Styling**: Tailwind CSS with custom theme extensions (e.g., `.bg-neo`, `.rounded-neo`).
- **Content Storage**: Content is currently loaded from local JSON files located in `src/content/modules/[moduleName]/chapters/[chapter.json]`.
- **Validation**: All JSON content is strictly validated using Zod schemas found in `src/content/validation.ts`. If the JSON fails validation, a `Film Validation Error` is logged and the UI might crash or misbehave if properties are missing.

## 2. Topic Flow & Stage Progression

The main user experience is driven by `src/components/TopicFlow.tsx`, which sequences learning into distinct **Stages**:

1. **Understand (`PREPARE`)**: Theoretical instruction, visualizers, and block-based content rendering (`TeachingBlock`).
2. **Practice (`PRACTICE`)**: Segmented into Coding, Math, and Concept tabs for hands-on exercises.
3. **Quiz (`TEST`)**: Cognitive assessment to measure mastery across dimensions (Theory, Intuition, Numerical, etc.).
4. **Apply (`APPLY`)**: Real-world application milestones.

> **Note on Navigation**: `TopicFlow` auto-advances to the next stage upon completion of the current one. Components like `QuizCell` explicitly use a callback (`onComplete`) to trigger the advance, allowing the user to review their results before moving forward.

## 3. JSON Chapter Schema (`src/content/validation.ts`)

When creating or modifying a Chapter JSON file, strictly adhere to this structure:

```json
{
  "id": "module-name-chapter-id",
  "slug": "chapter-slug",
  "title": "Chapter Title",
  "stages": {
    "understand": {
      "blocks": [
        {
          "type": "text", // e.g., 'text', 'intuition', 'historical', 'comparison', 'example', 'code', 'diagram'
          "title": "Optional Title",
          "content": "String content or markdown text.",
          "data": {} // Optional complex structured data (e.g., for visualizers or tables)
        }
      ]
    },
    "practice": {
      "tabs": {
        "math": { "questions": [ { "id": "m1", "question": "...", "answer": "...", "hint": "..." } ] },
        "coding": { "questions": [ /* similar structure */ ] },
        "concept": { "questions": [ /* similar structure */ ] }
      }
    },
    "quiz": {
      "questions": [
        {
          "id": "q1",
          "type": "mcq", // or 'numerical', 'true-false', 'interview'
          "question": "The question text",
          "options": ["A", "B", "C"], // For mcq / true-false
          "correctAnswer": 1, // CRITICAL: Use 'correctAnswer', NOT 'answer'! (Index for MCQ, string for numerical)
          "explanation": "Why this is correct.",
          "dimension": "Theory" // E.g., 'Theory', 'Intuition', 'Numerical', 'Practical'
        }
      ]
    },
    "apply": {
      "instruction": "Top level instruction.",
      "milestones": [
        { "id": "m1", "title": "Step 1", "description": "What to do." }
      ]
    }
  }
}
```

### ⚠️ Common Pitfalls to Avoid:
- **`correctAnswer` vs `answer`**: In the `quiz.questions` array, the correct property is **`correctAnswer`**. In the `practice.tabs.math.questions` array, the property is typically **`answer`**. Using `"answer"` instead of `"correctAnswer"` in a Quiz will pass typescript loosely but will trigger a runtime `TypeError` (`Cannot read properties of undefined (reading 'toString')`) inside `QuizCell.tsx`!
- **Zero-Indexed MCQs**: For multiple-choice questions (`"type": "mcq"`), the `correctAnswer` is a `0`-based integer index corresponding to the `options` array.
- **Numerical Answers**: For `"type": "numerical"`, the `correctAnswer` should be a `string` (e.g., `"2"`, `"3.14"`), as `QuizCell.tsx` will compare it via `.toString().trim()`.

## 4. Text Rendering (`MathRenderer.tsx`)

All dynamic text in `TopicFlow` (whether in a block, a quiz, or a practice tab) passes through `MathRenderer.tsx`. 

**Capabilities:**
- Inline Math: `$ equation $`
- Block Math: `$$ equation $$`
- Bold Text: `**bold text**`
- Italic Text: `*italic text*`

When writing JSON content, feel free to heavily interleave LaTeX and Markdown syntax to make the content rigorous and visually clear. Do NOT use standard markdown for bold inside an actual mathematical block (e.g., don't do `$\mathbf{x}$` using `**x**`, stick to LaTeX `\mathbf{}` for math).
