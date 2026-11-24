-- Quarto Lua filter for TriLens Typst PDF output:
-- 1. Stage ../outputs/figures/* inside docs/final_report_files/figures/ so `quarto render docs/final_report.md --to typst`
--    compiles cleanly under Typst's project root without mutating docs/final_report.md.
-- 2. Wrap every (Image/Figure + *Figure N:...*) and (Table + *Table N:...*) pair inside an indivisible Typst
--    `#block(breakable: false)` so captions are NEVER orphaned onto the following page.

local function ensure_dir(path)
  if pandoc.system and pandoc.system.make_directory then
    pcall(pandoc.system.make_directory, path, true)
  end
end

local function copy_file(src, dst)
  local inp = io.open(src, "rb")
  if not inp then
    return false
  end
  local data = inp:read("*a")
  inp:close()
  local out = io.open(dst, "wb")
  if not out then
    return false
  end
  out:write(data)
  out:close()
  return true
end

local function stage_image(el)
  if not FORMAT:match("typst") then
    return nil
  end
  local src = el.src
  if not src:match("^%.%./") then
    return nil
  end
  local input_file = PANDOC_STATE.input_files[1] or "docs/final_report.md"
  local input_dir = pandoc.path.directory(input_file)
  if input_dir == "" then
    input_dir = "."
  end
  local abs_src = pandoc.path.normalize(pandoc.path.join({ input_dir, src }))
  local base = pandoc.path.filename(src)
  local stem = pandoc.path.split_extension(pandoc.path.filename(input_file))
  local rel_dir = stem .. "_files/figures"
  local dst_dir = pandoc.path.join({ input_dir, rel_dir })
  ensure_dir(dst_dir)
  local dst = pandoc.path.join({ dst_dir, base })
  if copy_file(abs_src, dst) then
    el.src = rel_dir .. "/" .. base
    return el
  end
  return nil
end

local function is_image_block(blk)
  if not blk then
    return false
  end
  if blk.t == "Figure" then
    return true
  end
  if (blk.t == "Para" or blk.t == "Plain") and #blk.content == 1 and blk.content[1].t == "Image" then
    return true
  end
  return false
end

local function is_caption_block(blk, kind_pat)
  if not blk or blk.t ~= "Para" or #blk.content ~= 1 or blk.content[1].t ~= "Emph" then
    return false
  end
  local txt = pandoc.utils.stringify(blk)
  return txt:match(kind_pat) ~= nil
end

local function keep_with_captions(blocks)
  if not FORMAT:match("typst") then
    return nil
  end
  local out = pandoc.List()
  local i = 1
  local n = #blocks
  while i <= n do
    local cur = blocks[i]
    local nxt = (i < n) and blocks[i + 1] or nil
    local pair_fig = is_image_block(cur) and is_caption_block(nxt, "^Fig")
    local pair_tbl = (cur.t == "Table") and is_caption_block(nxt, "^Tab")
    if pair_fig or pair_tbl then
      out:insert(pandoc.RawBlock("typst", "#block(breakable: false, width: 100%, above: 0.55em, below: 0.55em)[\n"))
      out:insert(cur)
      out:insert(pandoc.RawBlock("typst", "#v(0.25em, weak: true)\n#set text(size: 8.3pt, fill: luma(45))\n"))
      out:insert(nxt)
      out:insert(pandoc.RawBlock("typst", "\n]\n"))
      i = i + 2
    else
      out:insert(cur)
      i = i + 1
    end
  end
  return out
end

return {
  { Image = stage_image },
  { Blocks = keep_with_captions },
}
