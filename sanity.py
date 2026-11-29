from run_batch import grade, TASKS

fence = chr(96) * 3
t = TASKS["he106_factorial_list"]
good = fence + "python\nimport math\ndef f(n):\n    return [math.factorial(i) if i%2==0 else i*(i+1)//2 for i in range(1,n+1)]\n" + fence
bad = fence + "python\ndef f(n):\n    return [0]*n\n" + fence
print("good:", grade(good, t), " bad:", grade(bad, t))