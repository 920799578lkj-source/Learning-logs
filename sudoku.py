board = [["5","3",".",".","7",".",".",".","."],
         ["6",".",".","1","9","5",".",".","."],
         [".","9","8",".",".",".",".","6","."],
         ["8",".",".",".","6",".",".",".","3"],
         ["4",".",".","8",".","3",".",".","1"],
         ["7",".",".",".","2",".",".",".","6"],
         [".","6",".",".",".",".","2","8","."],
         [".",".",".","4","1","9",".",".","5"],
         [".",".",".",".","8",".",".","7","9"]]
board_int = [[0 if ch =='.' else int(ch) for ch in row] for row in board]
def basic_element(boards):
    rows = [row[:] for row in boards]
    cols = [[boards[r][c] for r in range(9)] for c in range(9)]
    boxes = [[boards[r][c] for r in range(i,i+3) for c in range(j,j+3)]
         for i in (0,3,6) for j in (0,3,6)]
    return rows, cols, boxes

def related_list(rows,cols,boxes,r,c,n):
    row  = {x for x in rows[r]}
    col  = {y for y in cols[c]}
    box  = {z for z in boxes[n]}
    related_total = set(row) | set(col) | set(box)
    related_total.discard(0)
    return related_total

def possible_number(dict):
    possible = {x for x in range(1,10) if x not in dict}
    return possible

def circle(boards):
    for r in range(9):
        for c in range(9):
            i = r//3
            j = c//3
            n = 3*i + j
            if boards[r][c] != 0:
                continue
            else:
                rows, cols, boxes = basic_element(boards)
                possible_r_c = related_list(rows,cols,boxes,r,c,n)
                potential_r_c = possible_number(possible_r_c)
                if len(potential_r_c) == 1:
                    boards[r][c] = potential_r_c.pop()
                else:
                    continue
    return boards

def has_zero(boards):
    return any(0 in row for row in boards)

def printer(boards):
    for row in boards:
        print(row)

def solution(boards):
    while True:
        prev = [row[:] for row in boards]
        circle(boards)
        if prev == boards:
            break
    if not has_zero(boards):
        return True
    rows, cols, boxes = basic_element(boards)
    best_choice = None
    spe_best_choice = None
    for r in range(9):
        for c in range(9):
            if boards[r][c] != 0:
                continue 
            i = r//3
            j = c//3
            n = 3*i + j
            possible_r_c = related_list(rows,cols,boxes,r,c,n)
            potential_r_c = possible_number(possible_r_c)
            if not potential_r_c:
                return False
            if best_choice == None or len(spe_best_choice)>len(potential_r_c):
                best_choice = (r,c)
                spe_best_choice = potential_r_c
    r, c = best_choice
    for x in spe_best_choice:
        boards[r][c] = x 
        if solution(boards):
            return True
        boards[r][c] = 0


solution(board_int)
printer(board_int)







                

    








