const DARK_PALETTE = Dict(
    "#000000" => "#deebf4", "#465f71" => "#afc4d4", "#68727b" => "#a3adb7", "#303c48" => "#cbd5de",
    "#285ca6" => "#9ec6ff", "#b14f20" => "#f3ae75", "#ffffff" => "#0f1c27", "#f7f7f7" => "#182b39",
    "#a4aab0" => "#65737d", "#d7d7d7" => "#2c4455",
    # Tints of the spatial factor in the matrix schematic.
    "#c57b58" => "#c19062", "#e0b9a6" => "#6a5646", "#e8cabc" => "#54473e",
    "#f4e6e0" => "#2f302e", "#fcf2eb" => "#262b2f",
)

function recolor_svg(value)
    property = match(r"\A(fill|stroke):([^;]+);\z", value)
    color = property[2]
    color == "none" && return value
    parts = match(r"\Argb\(([\d.]+)%,([\d.]+)%,([\d.]+)%\)\z", color)
    require(parts !== nothing, "Unrecognized SVG color: $color")
    hex = "#" * join(string(round(Int, parse(Float64, part) * 255 / 100); base=16, pad=2) for part in parts.captures)
    require(haskey(DARK_PALETTE, hex), "Add an explicit dark palette mapping for $hex")
    return "$(property[1]):$(DARK_PALETTE[hex]);"
end

function dark_svg(original)
    document = EzXML.parsexml(original)
    bounds = split(EzXML.root(document)["viewBox"])
    require(length(bounds) == 4, "Expected a four-component SVG viewBox")
    x, y, width, height = bounds
    themed = replace(original, r"(fill|stroke):([^;]+);" => recolor_svg)
    background = "<rect x=\"$x\" y=\"$y\" width=\"$width\" height=\"$height\" fill=\"#0f1c27\"/>"
    themed = replace(themed, r"(<svg\b[^>]*)(>)" => s"\1 style=\"fill:#deebf4;\"\2"; count=1)
    themed = replace(themed, r"<svg\b[^>]*>" => tag -> tag * "\n" * background; count=1)
    EzXML.parsexml(themed)
    return themed
end

function build_dark_svg(source, target)
    # Transform the original bytes, rather than reserializing paths or glyphs.
    write(target, dark_svg(read(source, String)))
    println(target)
    return nothing
end
