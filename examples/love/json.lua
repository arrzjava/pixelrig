-- Minimal JSON decoder (LÖVE does not read JSON on its own). Enough for PixelRig's JSON:
-- objects, lists, strings, numbers, true, false and null. Usage: json.decode(text)

local json = {}

local ESCAPES = { ['"'] = '"', ["\\"] = "\\", ["/"] = "/", b = "\b", f = "\f", n = "\n", r = "\r", t = "\t" }

local function fail(text, i, expected)
  local line = select(2, text:sub(1, i):gsub("\n", "")) + 1
  error(("invalid JSON on line %d: expected %s"):format(line, expected), 0)
end

local function skip(text, i)
  return text:find("[^ \t\r\n]", i) or #text + 1
end

local function utf8_of(n) -- basic plane only, which covers the \uXXXX escapes used here
  if n < 0x80 then
    return string.char(n)
  elseif n < 0x800 then
    return string.char(0xC0 + math.floor(n / 64), 0x80 + n % 64)
  end
  return string.char(0xE0 + math.floor(n / 4096), 0x80 + math.floor(n / 64) % 64, 0x80 + n % 64)
end

local function read_string(text, i)
  local pieces = {}
  i = i + 1
  while true do
    local c = text:sub(i, i)
    if c == "" then
      fail(text, i, "a closing quote")
    elseif c == '"' then
      return table.concat(pieces), i + 1
    elseif c == "\\" then
      local e = text:sub(i + 1, i + 1)
      if e == "u" then
        local hex = text:match("^%x%x%x%x", i + 2) or fail(text, i, "4 hexadecimal digits")
        pieces[#pieces + 1] = utf8_of(tonumber(hex, 16))
        i = i + 6
      else
        pieces[#pieces + 1] = ESCAPES[e] or fail(text, i, "a valid escape")
        i = i + 2
      end
    else
      pieces[#pieces + 1] = c
      i = i + 1
    end
  end
end

local function read_value(text, i)
  i = skip(text, i)
  local c = text:sub(i, i)
  if c == '"' then
    return read_string(text, i)
  elseif c == "{" or c == "[" then
    local closing = c == "{" and "}" or "]"
    local out = {}
    i = skip(text, i + 1)
    if text:sub(i, i) == closing then return out, i + 1 end
    while true do
      local key
      if c == "{" then
        i = skip(text, i)
        if text:sub(i, i) ~= '"' then fail(text, i, "a field name in quotes") end
        key, i = read_string(text, i)
        i = skip(text, i)
        if text:sub(i, i) ~= ":" then fail(text, i, "':'") end
        i = i + 1
      else
        key = #out + 1
      end
      out[key], i = read_value(text, i)
      i = skip(text, i)
      local following = text:sub(i, i)
      if following == closing then return out, i + 1 end
      if following ~= "," then fail(text, i, "',' or '" .. closing .. "'") end
      i = i + 1
    end
  end
  for word, value in pairs({ ["true"] = true, ["false"] = false, ["null"] = json }) do
    if text:sub(i, i + #word - 1) == word then
      if value == json then return nil, i + #word end
      return value, i + #word
    end
  end
  local number = text:match("^-?%d+%.?%d*[eE]?[+-]?%d*", i)
  if number and tonumber(number) then return tonumber(number), i + #number end
  fail(text, i, "a value")
end

function json.decode(text)
  local value, i = read_value(text, 1)
  if skip(text, i) <= #text then fail(text, i, "the end of the text") end
  return value
end

return json
