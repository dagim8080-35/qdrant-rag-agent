export function normalizeLatexDelimiters(input: string): string {
  // Split on fenced code blocks or inline code so code snippets stay untouched.
  const segments = input.split(/(```[\s\S]*?```|`[^`\n]+`)/g);
  return segments
    .map((segment, index) => {
      if (index % 2 === 1) return segment;
      let text = segment;
      // Convert LaTeX display \[ ... \] -> $$ ... $$
      text = text.replace(/\\\[([\s\S]*?)\\\]/g, (_m, inner: string) => {
        return `\n$$\n${inner.trim()}\n$$\n`;
      });
      // Convert LaTeX inline \( ... \) -> $ ... $
      text = text.replace(/\\\(([\s\S]*?)\\\)/g, (_m, inner: string) => {
        return `$${inner.trim()}$`;
      });
      // Trim accidental whitespace inside single-dollar math ($ f(t) $ -> $f(t)$)
      // while avoiding currency like "$100 and $200".
      text = text.replace(
        /(?<!\\)(?<!\$)\$(?!\$)([^\n$]+?)(?<!\\)\$(?!\$)/g,
        (match, inner: string) => {
          const trimmed = inner.trim();
          if (!trimmed) return match;
          if (/^\d[\d,.\s]*$/.test(trimmed)) return match;
          return `$${trimmed}$`;
        },
      );
      return text;
    })
    .join("");
}
