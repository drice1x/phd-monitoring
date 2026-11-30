# Auftrag 006 Teil A: remove comments (# ... and =begin/=end) from Ruby code with Ripper's lexer.
# stdin: code. stdout: JSON {"code": stripped, "comment_chars": n, "tokens_equal": bool, "ok": bool}
# tokens_equal: the token sequence without comments/whitespace/newlines is identical before and after.
require "ripper"
require "json"

SKIP = %i[on_comment on_embdoc_beg on_embdoc on_embdoc_end].freeze
WS = %i[on_sp on_nl on_ignored_nl on_comment on_embdoc_beg on_embdoc on_embdoc_end on_semicolon].freeze

def sig(src)
  Ripper.lex(src).reject { |t| WS.include?(t[1]) }.map { |t| [t[1], t[2]] }
end

src = $stdin.read
toks = Ripper.lex(src)
ok = toks.map { |t| t[2] }.join == src
out = +""
comment_chars = 0
toks.each do |t|
  if SKIP.include?(t[1])
    comment_chars += t[2].chomp.length
    out << "\n" if t[2].end_with?("\n")  # keep the line count (comment-only lines are dropped later)
  else
    out << t[2]
  end
end
puts JSON.generate({ "code" => out, "comment_chars" => comment_chars, "tokens_equal" => sig(src) == sig(out),
                     "ok" => ok && !Ripper.sexp(out).nil? })
