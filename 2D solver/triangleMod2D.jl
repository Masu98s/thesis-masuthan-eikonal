module Triangle_Mod

export angle, Triangle_ , calculateEdgeLength, gpu_calculateEdgeLength

using Ferrite


#Node
struct Node_
    x
    y
end

#Edge
struct Edge
    nodes::NTuple{2,Node_}
end

#Triangle
struct Triangle_
    nodes::NTuple{3,Int}
    edges::NTuple{3,Edge}
    angles::NTuple{3,Float64}
end

#calculate Angle
function angle(a, b)
    posX1 = (a.nodes[2].x - a.nodes[1].x)
    posY1 = (a.nodes[2].y - a.nodes[1].y)
    vec1 = [posX1, posY1]
    posX2 = (b.nodes[2].x - b.nodes[1].x)
    posY2 = (b.nodes[2].y - b.nodes[1].y)
    vec2 = [posX2, posY2]
    
    return acosd(clamp(vec1⋅vec2/(norm(vec1)*norm(vec2)), -1, 1))
end

#get Triangle Information
function Triangle_(i::Int, grid)
    kells = Array{Tuple{Node{2,Float64},Node{2,Float64}}, 1}() 
    d = Dict{Int, Array{Edge}}()
    
    #edges = [Set{Tuple{Node{2,Float64},Node{2,Float64}}}() for k=1:1, j=1:4]
    
        edges = Array{Tuple{Node{2,Float64},Node{2,Float64}}, 1}()
        edg = Array{Edge,1}()
        nod = Array{Int,1}()
        for k in 1:3
            
            e = grid.cells[i].nodes[k]
            c = k+1
            if(c == 4) 
                c = c%3
            end
            e1 = grid.cells[i].nodes[c]
            nodesidcx = getnodes(grid, e);
            nodesidcx1 = getnodes(grid,e1);
            t1 = Node_(nodesidcx.x[1], nodesidcx.x[2])
            t2 = Node_(nodesidcx1.x[1], nodesidcx1.x[2])
            nd = Edge((t1,t2))
            push!(edg, nd)
            push!(nod,e)
        
        end
        #edg[1] geht von 1 nach 2
        #edge[2] geht von 2 nach 3
        #edg[3] geht von 1 nach 3
        #angle(1,3) ist v1 
        #angle(1,2) ist v2 
        #angle(2,3) ist v3 
        return Triangle_((nod[1],nod[2],nod[3]),(edg[1],edg[3],edg[2]),(180-angle(edg[1],edg[3]),180-angle(edg[1],edg[2]),180-angle(edg[2],edg[3])))
        #push!(d, i => edg)
        #show(edg)
    
end


#input: nodes
function calculateEdgeLength(a,b)
    calculatedVector = (b.x - a.x)
    #length = sqrt( (calculatedVector[1])^2 + (calculatedVector[2])^2)
    return calculatedVector
end

#gpu_function
function gpu_calculateEdgeLength(c,a,b)
    #gpu = CuArray{Float32}(undef, 2)
    c[1] = (b.x - a.x)[1]
    c[2] = (b.x - a.x)[2]
    
    #length = sqrt( (calculatedVector[1])^2 + (calculatedVector[2])^2)
    return nothing
end


end # end of module
