-- Quarto Lua filter: stage ../outputs/figures/* inside docs/final_report_files/figures/
-- so `quarto render docs/final_report.md --to typst` compiles cleanly under Typst's project root
-- without mutating docs/final_report.md or leaving untracked files (docs/*_files/ is gitignored).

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

function Image(el)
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
