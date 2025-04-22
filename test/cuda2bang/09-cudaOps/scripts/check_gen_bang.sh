BANG_DIR="../gen_bang_ops"  

for file in "$BANG_DIR"/*.mlu; do  
  if [[ ! -f "$file" ]]; then  
    echo "There is no .mlu file."  
    exit 1  
  fi  

  left_braces=$(grep -o "{" "$file" | wc -l)  
  right_braces=$(grep -o "}" "$file" | wc -l)  

  if [[ $left_braces -ne $right_braces ]]; then  
    echo "File '$file' is not completed. "  
  fi  
done  

echo "All .mlu file is completed. "  
exit 0  