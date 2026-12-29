"""
Python REPL Tool
Allows the agent to execute Python code interactively and see the output,
crucial for solving advanced math (FrontierMath) and verifying scripts.
"""

import os
import textwrap

class PythonREPLTool:
    description = (
        "Executes a block of Python code in an isolated Docker sandbox environment and returns stdout/stderr. "
        "Use this for math calculations, data analysis, or testing logic. "
        "Make sure to print() the results you want to see."
    )

    def run(self, code: str) -> str:
        # We execute this through the BashTool which is sandboxed
        from aj_assistant.tools.bash_tool import BashTool
        
        bash_tool = BashTool()
        
        # Write the python code to a temporary file in the workspace
        workspace = bash_tool.cwd
        script_path = os.path.join(workspace, ".temp_repl_script.py")
        
        try:
            with open(script_path, "w") as f:
                f.write(code)
            
            # Execute it via the sandbox
            result = bash_tool.run("python3 .temp_repl_script.py")
            
            # Cleanup
            if os.path.exists(script_path):
                os.remove(script_path)
                
            if not result.strip() and "❌ Error" not in result and "Exit" not in result:
                return "Execution successful, but no output (did you forget to use print()?)."
                
            return result
        except Exception as e:
            return f"Execution Failed: {str(e)}"
